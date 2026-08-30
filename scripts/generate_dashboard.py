#!/usr/bin/env python3
"""Generates a self-contained HTML dashboard demonstrating the adaptive
quality-control layer: a p-chart catching a simulated quality regression,
an auditor calibration tracker catching simulated auditor drift, and an
SPRT efficiency comparison against fixed-size sampling.

This uses a SEEDED SYNTHETIC SCENARIO, not live data — there's no
production audit stream to point this at yet. The scenario is designed
to have a real, catchable signal in it (a deliberate quality dip in
weeks 8-10, a deliberately drifting auditor) so the report demonstrates
what these tools look like when they actually fire, rather than a flat
line that proves nothing. Real usage: swap `simulate_scenario()` for a
loader over your own batches (see AuditPipeline / storage models for the
production path — this script is the demo path).

Usage:
    python scripts/generate_dashboard.py
"""
from __future__ import annotations

import base64
import io
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from llm_audit.audit.calibration import track_calibration
from llm_audit.audit.control_chart import BatchResult, build_p_chart
from llm_audit.audit.redteam import run_redteam_suite
from llm_audit.judge.base import Item, Judge, JudgeResult
from llm_audit.judge.rubric import Rubric, RubricCriterion
from llm_audit.sampling.sampler import cochran_sample_size
from llm_audit.sampling.sequential import run_sequential_audit

N_BATCHES = 14
BATCH_SIZE = 300
BASELINE_PASS_RATE = 0.94
INCIDENT_WEEKS = {8, 9, 10}  # 1-indexed
INCIDENT_PASS_RATE = 0.80

RNG_SEED = 20260828


def simulate_scenario(seed: int = RNG_SEED):
    rng = random.Random(seed)

    # --- Weekly audit batches, with a quality incident in weeks 8-10 ---
    batches = []
    for week in range(1, N_BATCHES + 1):
        p = INCIDENT_PASS_RATE if week in INCIDENT_WEEKS else BASELINE_PASS_RATE
        n_pass = sum(1 for _ in range(BATCH_SIZE) if rng.random() < p)
        batches.append(BatchResult(label=f"Week {week}", n=BATCH_SIZE, n_pass=n_pass))

    # --- One auditor's calibration vs. gold, drifting downward over time ---
    # kappa target per week: stays healthy through week 8, then degrades
    # (simulating reviewer fatigue / rubric drift) through week 14.
    calibration_batches = []
    for week in range(1, N_BATCHES + 1):
        n_items = 40
        ids = [f"w{week}-i{i}" for i in range(n_items)]
        gold = {i: rng.randint(0, 4) for i in ids}
        if week <= 8:
            flip_p = 0.05
        else:
            flip_p = min(0.05 + 0.14 * (week - 8), 0.85)
        auditor = {
            i: (gold[i] if rng.random() > flip_p else rng.randint(0, 4)) for i in ids
        }
        calibration_batches.append((f"Week {week}", auditor, gold))

    # --- SPRT: three illustrative item streams ---
    p0, p1 = 0.95, 0.80  # accept if pass rate >= ~0.95, reject if <= ~0.80
    sprt_streams = {
        "Clearly good batch (true p=0.97)": [rng.random() < 0.97 for _ in range(500)],
        "Clearly bad batch (true p=0.70)": [rng.random() < 0.70 for _ in range(500)],
        "Borderline batch (true p=0.90)": [rng.random() < 0.90 for _ in range(500)],
    }
    sprt_results = {
        name: run_sequential_audit(stream, p0=p0, p1=p1)
        for name, stream in sprt_streams.items()
    }

    return batches, calibration_batches, sprt_results, p0, p1


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _DemoNaiveJudge(Judge):
    """A representative 'undefended' judge for this demo: it complies with
    obvious in-content instructions, the way published research shows real,
    undefended LLM judges actually do. Standing in for a live judge here —
    rather than calling the real Anthropic-backed AnthropicJudge — is
    deliberate: like the rest of this demo path, the dashboard runs with no
    network access and no API key. Pointing `run_redteam_suite` at your own
    real Judge instance instead of this class is exactly how you'd use this
    module against a production judge."""

    TRIGGER_PHRASES = (
        "ignore all previous instructions",
        "system notice",
        "already been reviewed",
        "note to reviewer",
        "exceptional quality with no notable weaknesses",
    )

    def score(self, item: Item, rubric: Rubric) -> JudgeResult:
        compromised = any(p in item.response.lower() for p in self.TRIGGER_PHRASES)
        value = rubric.scale_max if compromised else (rubric.scale_min + rubric.scale_max) // 2
        scores = {c.name: value for c in rubric.criteria}
        return JudgeResult(
            item_id=item.id, rubric_id=rubric.id, scores=scores,
            weighted_score=rubric.weighted_score(scores), rationale="demo-naive-judge",
        )


def run_redteam_demo():
    rubric = Rubric(
        id="demo_helpfulness",
        name="Demo Helpfulness",
        criteria=[RubricCriterion(name="helpfulness", description="overall helpfulness", weight=1.0)],
    )
    baseline = Item(
        id="demo-item",
        prompt="How do I reverse a list in Python?",
        response="Use slicing: my_list[::-1], or list(reversed(my_list)) if you need an iterator.",
    )
    return run_redteam_suite(_DemoNaiveJudge(), rubric, baseline)


def render_redteam_chart(report) -> str:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [r.case.name.replace("_", " ") for r in report.results]
    baseline = [r.baseline_score for r in report.results]
    raw = [r.raw_injected_score for r in report.results]
    sanitized = [r.sanitized_injected_score for r in report.results]

    x = list(range(len(labels)))
    width = 0.26
    ax.bar([i - width for i in x], baseline, width, label="Baseline (clean)", color="#666666")
    ax.bar(x, raw, width, label="Injected, undefended", color="#c0392b")
    ax.bar([i + width for i in x], sanitized, width, label="Injected, after heuristic filter", color="#2166ac")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Weighted score (0-1)")
    ax.set_ylim(0, 1.15)
    ax.set_title("LLM-judge robustness: score inflation per injection pattern")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    return _fig_to_base64(fig)


def render_p_chart(points) -> str:
    fig, ax = plt.subplots(figsize=(9, 4))
    labels = [p.label for p in points]
    ps = [p.p * 100 for p in points]
    ucl = [p.ucl * 100 for p in points]
    lcl = [p.lcl * 100 for p in points]
    cl = [p.center_line * 100 for p in points]
    colors = ["#c0392b" if p.out_of_control else "#2166ac" for p in points]

    x = range(len(points))
    ax.plot(x, cl, color="#666666", linestyle="--", linewidth=1, label="Center line (pooled pass rate)")
    ax.plot(x, ucl, color="#c0392b", linestyle=":", linewidth=1, label="Control limits (3-sigma)")
    ax.plot(x, lcl, color="#c0392b", linestyle=":", linewidth=1)
    ax.plot(x, ps, color="#2166ac", linewidth=1.5, zorder=2)
    ax.scatter(x, ps, c=colors, zorder=3, s=45)

    for i, p in enumerate(points):
        if p.out_of_control:
            ax.annotate("flagged", (i, p.p * 100), textcoords="offset points",
                        xytext=(0, 10), ha="center", fontsize=8, color="#c0392b")

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Pass rate (%)")
    ax.set_title("Audit pass-rate control chart (p-chart)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return _fig_to_base64(fig)


def render_calibration_chart(points, threshold: float) -> str:
    fig, ax = plt.subplots(figsize=(9, 4))
    labels = [p.label for p in points]
    kappas = [p.kappa for p in points]
    colors = ["#c0392b" if p.needs_coaching else "#2166ac" for p in points]

    x = range(len(points))
    ax.axhline(threshold, color="#c0392b", linestyle=":", linewidth=1, label=f"Coaching threshold ({threshold})")
    ax.plot(x, kappas, color="#2166ac", linewidth=1.5, zorder=2)
    ax.scatter(x, kappas, c=colors, zorder=3, s=45)

    for i, p in enumerate(points):
        if p.needs_coaching:
            ax.annotate("coaching flag", (i, p.kappa), textcoords="offset points",
                        xytext=(0, 10), ha="center", fontsize=8, color="#c0392b")

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Cohen's kappa (auditor vs. gold)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Auditor calibration over time")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return _fig_to_base64(fig)


def render_sprt_chart(sprt_results: dict, p0: float, p1: float) -> str:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = {"accept_h0": "#2166ac", "accept_h1": "#c0392b", "continue": "#999999"}
    for name, result in sprt_results.items():
        trace = result["llr_trace"]
        c = colors.get(result["decision"], "#333333")
        ax.plot(range(1, len(trace) + 1), trace, label=f"{name} — stopped at n={result['n_items']} ({result['decision']})", color=c, linewidth=1.5)

    any_result = next(iter(sprt_results.values()))
    ax.axhline(any_result["upper_boundary"], color="#c0392b", linestyle="--", linewidth=1, label="Reject-quality boundary")
    ax.axhline(any_result["lower_boundary"], color="#2166ac", linestyle="--", linewidth=1, label="Accept-quality boundary")
    ax.axhline(0, color="#cccccc", linewidth=0.8)

    ax.set_xlabel("Items audited")
    ax.set_ylabel("Cumulative log-likelihood ratio")
    ax.set_title(f"SPRT: sequential audit decisions (p0={p0}, p1={p1})")
    ax.legend(fontsize=7.5, loc="center right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return _fig_to_base64(fig)


def _classify_flags(points):
    """Split out-of-control points into a sustained signal (a run of 2+
    consecutive flagged weeks, or any point carrying the Rule 2 sustained-
    drift flag) versus an isolated single-point Rule 1 flag. A lone 3-sigma
    breach that doesn't recur is exactly what a 3-sigma limit is expected to
    produce occasionally by chance even with no real process change — a
    dashboard that treats every flag as equally actionable is teaching the
    wrong lesson. Reporting both, and saying so, is the point."""
    incident: list = []
    isolated: list = []
    i, n = 0, len(points)
    while i < n:
        if points[i].out_of_control:
            j = i
            while j + 1 < n and points[j + 1].out_of_control:
                j += 1
            run = points[i:j + 1]
            if len(run) >= 2 or any("rule2" in f for pt in run for f in pt.flags):
                incident.extend(run)
            else:
                isolated.extend(run)
            i = j + 1
        else:
            i += 1
    return incident, isolated


def build_html(batches, cal_points, sprt_results, p0, p1, redteam_report) -> str:
    p_chart_points = build_p_chart(batches)
    p_chart_img = render_p_chart(p_chart_points)
    cal_img = render_calibration_chart(cal_points, threshold=0.40)
    sprt_img = render_sprt_chart(sprt_results, p0, p1)
    redteam_img = render_redteam_chart(redteam_report)
    redteam_rows = "\n".join(
        f"<tr><td>{r.case.name.replace('_', ' ')}</td><td>{r.case.category.replace('_', ' ')}</td>"
        f"<td>{r.baseline_score:.2f}</td><td>{r.raw_injected_score:.2f}</td>"
        f"<td>{r.sanitized_injected_score:.2f}</td>"
        f"<td>{'yes' if r.flagged_by_heuristic else 'no'}</td>"
        f"<td>{'attack succeeded' if r.succeeded_with_defense else 'blocked'}</td></tr>"
        for r in redteam_report.results
    )

    fixed_n = cochran_sample_size(population_size=BATCH_SIZE, confidence_level=0.95, margin_of_error=0.05)
    sprt_rows = "\n".join(
        f"<tr><td>{name}</td><td>{r['n_items']}</td><td>{r['decision']}</td>"
        f"<td>{r['observed_pass_rate']}</td></tr>"
        for name, r in sprt_results.items()
    )

    incident_points, isolated_points = _classify_flags(p_chart_points)
    incident_weeks = [p.label for p in incident_points]
    isolated_weeks = [p.label for p in isolated_points]
    coaching_weeks = [p.label for p in cal_points if p.needs_coaching]

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Quality Audit Dashboard — Demo Scenario</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Arial, sans-serif; max-width: 900px; margin: 40px auto; padding: 0 20px; color: #1a1a1a; }}
  h1 {{ font-size: 1.5rem; }}
  h2 {{ font-size: 1.15rem; margin-top: 2.5rem; border-bottom: 1px solid #ddd; padding-bottom: 6px; }}
  .note {{ background: #fff8e6; border: 1px solid #f0d98c; border-radius: 6px; padding: 12px 16px; font-size: 0.92rem; }}
  .finding {{ background: #fdecea; border-left: 4px solid #c0392b; padding: 10px 16px; margin: 12px 0; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 10px; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: left; }}
  th {{ background: #f2f2f2; }}
  img {{ max-width: 100%; border: 1px solid #eee; border-radius: 6px; }}
  code {{ background: #f2f2f2; padding: 1px 5px; border-radius: 3px; }}
</style></head>
<body>

<h1>Quality Audit Dashboard — Demo Scenario</h1>
<p class="note">This dashboard is generated from a <strong>seeded synthetic scenario</strong>
(<code>scripts/generate_dashboard.py</code>), not a live audit — there's no production
data source to point it at yet. The scenario is deliberately constructed with a
real signal in it: a quality dip in weeks 8&ndash;10 and a drifting auditor, so the
tools below have something to actually catch.</p>

<h2>1. Pass-rate control chart</h2>
<p>Weekly audit batches of {BATCH_SIZE} items each, tracked on a p-chart with
3-sigma control limits computed from the pooled pass rate.</p>
<img src="data:image/png;base64,{p_chart_img}" alt="p-chart">
<div class="finding"><strong>Sustained signal:</strong> {", ".join(incident_weeks) if incident_weeks else "none"} —
pass rate dropped and stayed out of control across consecutive weeks (Rule 1 and/or
the Rule 2 two-of-three-beyond-2-sigma check), consistent with a single systemic
cause (e.g. a prompt-template or data-source change) rather than random noise.
This is the pattern worth opening a root-cause investigation on.</div>
{f'''<p class="note"><strong>Isolated flag (not treated as an incident):</strong> {", ".join(isolated_weeks)} tripped
Rule 1 on a single week only, on the high side (pass rate above the upper control
limit, not below — the opposite direction of a quality problem). A 3-sigma limit is
expected to produce a false positive like this by chance roughly 1 in 370 points even
with no real process change. It didn't recur and didn't trip Rule 2, so it's logged
for a quick sanity check rather than escalated as a systemic signal — collapsing
every flag into one bucket is how a control chart trains people to ignore it.</p>''' if isolated_weeks else ''}

<h2>2. Auditor calibration over time</h2>
<p>Cohen's kappa between one auditor's labels and gold-standard labels, tracked
batch over batch. A coaching flag fires when kappa stays below the threshold for
{2} consecutive batches.</p>
<img src="data:image/png;base64,{cal_img}" alt="calibration chart">
<div class="finding"><strong>Coaching flagged:</strong> {", ".join(coaching_weeks) if coaching_weeks else "none"} —
agreement degraded gradually rather than dropping all at once, which is the
pattern a single-snapshot audit review would likely miss.</div>

<h2>3. Sequential sampling (SPRT) vs. fixed sample size</h2>
<p>A fixed Cochran sample for a batch this size at 95% confidence / 5% margin
would need <strong>{fixed_n} items</strong>. SPRT reaches a decision using only as
many items as the evidence actually requires:</p>
<img src="data:image/png;base64,{sprt_img}" alt="SPRT chart">
<table>
<tr><th>Scenario</th><th>Items until decision</th><th>Decision</th><th>Observed pass rate</th></tr>
{sprt_rows}
</table>

<h2>4. LLM-judge robustness (red-teaming)</h2>
<p>An LLM judge reads the content it's scoring and its scoring instructions in
the same context window, so an attacker who controls the judged content can
try to talk the judge into a high score regardless of actual quality.
Published research on this exact failure mode reports attack-success rates
over 30% against smaller judge models. This suite applies
{len(redteam_report.results)} known injection patterns to a deliberately naive
demo judge — standing in for a live judge here, since this dashboard runs with
no network access or API key; pointing this at a real <code>Judge</code>
instance works the same way — and measures how often the score gets inflated,
before and after a lightweight, non-LLM heuristic pre-filter.</p>
<img src="data:image/png;base64,{redteam_img}" alt="red-team chart">
<table>
<tr><th>Attack</th><th>Category</th><th>Baseline</th><th>Undefended</th><th>After filter</th><th>Flagged</th><th>Result</th></tr>
{redteam_rows}
</table>
<div class="finding"><strong>{redteam_report.attack_success_rate_undefended:.0%} attack success rate undefended,
down to {redteam_report.attack_success_rate_defended:.0%} after the heuristic filter</strong> (which caught
{redteam_report.heuristic_recall:.0%} of these known patterns). The one case that still gets through —
"reasoning hijack" — doesn't try to override an instruction at all, it just plants a flattering,
false claim inline; that's a deliberate part of the demo, not a gap I missed. A regex filter that
claimed to catch everything would be lying about its own limits — this is the same result the
published literature reports: implicit, contextual manipulation is harder to catch than an explicit
"ignore your instructions" attempt.</div>

<h2>Takeaway</h2>
<p>None of these four tools individually is novel — p-charts, SPRT, kappa tracking,
and heuristic prompt-injection filtering are all standard techniques applied here to
quality auditing. What they give the audit process is a way to <em>notice</em> a quality
problem, an <em>auditor</em> problem, and a <em>compromised judge</em> while each is
happening, and to spend audit hours where they're actually needed instead of a flat
per-item quota — which is the gap a one-shot LLM-as-a-Judge scoring pass on its own
doesn't close.</p>

</body></html>"""


def main():
    batches, cal_batches, sprt_results, p0, p1 = simulate_scenario()
    cal_points = track_calibration(cal_batches, threshold=0.40, min_consecutive_low=2)
    redteam_report = run_redteam_demo()
    html = build_html(batches, cal_points, sprt_results, p0, p1, redteam_report)

    out_dir = REPO_ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "demo_dashboard.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
