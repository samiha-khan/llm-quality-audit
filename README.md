# LLM Quality Audit

An LLM-as-a-Judge quality-auditing framework: rubric-driven scoring, statistically
sized sampling, inter-rater agreement, and meta-audit / root-cause reporting for
LLM training and evaluation data.

Built as a portfolio project that deliberately mirrors the core responsibilities
of applied-science / quality-auditing roles focused on LLM evaluation — designing
auditing frameworks and SOPs, building LLM-as-a-Judge systems with evaluation
rubrics, applying statistical sampling methodology, running meta-audits of
auditor/judge performance, and doing root-cause analysis on quality issues.

## Why this exists

Auditing 100% of a large data collection workflow's output isn't feasible, and
manual auditing alone doesn't scale. This project is a small, working version of
the standard pattern used to solve that: define what "good" means as an explicit,
weighted rubric; draw a statistically defensible sample instead of everything;
score it with an LLM judge; and continuously check the judge itself against a
gold-standard set so you know whether to trust it.

```
┌─────────────┐    ┌──────────────────┐    ┌───────────────┐    ┌──────────────┐
│  Population  │ →  │ Statistical      │ →  │ LLM-as-a-Judge │ →  │ Audit Report │
│  of items    │    │ sampling         │    │ (rubric-driven)│    │ + meta-audit │
│ (n = large)  │    │ (Cochran +       │    │ Claude API     │    │ (root cause, │
│              │    │  stratified)     │    │                │    │  coaching)   │
└─────────────┘    └──────────────────┘    └───────────────┘    └──────────────┘
                                                     │
                                          gold labels on a subset
                                                     ↓
                                        judge-vs-gold agreement
                                        (Cohen's kappa) per criterion
```

## What's actually implemented

- **Rubrics** (`rubrics/*.yaml`) — four versioned, weighted rubrics (helpfulness,
  factual accuracy / groundedness, safety, instruction-following), validated with
  Pydantic so a rubric whose weights don't sum to 1.0 fails to load.
- **LLM-as-a-Judge** (`src/llm_audit/judge/anthropic_judge.py`) — calls the real
  Anthropic API, asks for strict JSON, and validates the response against the
  rubric's criteria before accepting it. The client is dependency-injected, so
  the test suite verifies prompt construction and response parsing (valid JSON,
  markdown-fenced JSON, missing criteria, out-of-range scores, non-JSON output)
  without any network access or API key.
- **Statistical sampling** (`src/llm_audit/sampling/sampler.py`) — Cochran's
  formula with finite-population correction to size a sample from a confidence
  level and margin of error, plus proportional stratified sampling so a minority
  category in the population isn't dropped from the audit entirely.
- **Inter-rater agreement & meta-audit** (`src/llm_audit/audit/agreement.py`,
  `meta_audit.py`) — Cohen's kappa (chance-corrected agreement) and percent
  agreement, plus a meta-audit that compares the judge's (or an auditor's) labels
  against gold-standard labels and ranks disagreements by size for targeted
  coaching/review.
- **Audit pipeline** (`src/llm_audit/audit/pipeline.py`) — orchestrates sample →
  score → persist → summarize, surfaces the weakest-scoring criterion as a
  root-cause signal, and runs the meta-audit automatically whenever sampled items
  carry gold labels.
- **Storage** (`src/llm_audit/storage/`) — SQLAlchemy models for items, judge
  results, and audit runs; SQLite by default, swap `DATABASE_URL` for Postgres
  with no code changes.
- **API** (`src/llm_audit/api/`) — a small FastAPI service (`GET /rubrics`,
  `POST /audit/run`) so the pipeline can be triggered over HTTP, not just the CLI.
- **Sequential sampling / SPRT** (`src/llm_audit/sampling/sequential.py`) —
  Wald's Sequential Probability Ratio Test as an alternative to a fixed Cochran
  sample: instead of auditing a fixed *n* every time, it audits one item at a
  time and stops as soon as the accumulated evidence is strong enough to accept
  "this batch is fine" or "this batch has a real problem," at chosen false-positive
  (`alpha`) and false-negative (`beta`) rates — a clearly good or clearly bad batch
  gets decided in a handful of items instead of the full fixed sample, while a
  genuinely borderline batch is allowed to run longer. This is "research new
  auditing methodologies" made concrete: a fixed sample size is the same cost
  whether the batch is obviously fine or obviously broken; SPRT spends audit
  budget where the uncertainty actually is.
- **Statistical process control / drift detection**
  (`src/llm_audit/audit/control_chart.py`) — a Shewhart p-chart over successive
  audit batches, with per-batch control limits (a smaller batch gets wider
  limits, since it's inherently noisier) and both Western Electric Rule 1 (a
  single point beyond 3-sigma) and Rule 2 (2-of-3 consecutive points beyond
  2-sigma on the same side — a sustained drift too small for any one point to
  trip Rule 1 alone). This is what turns "root-cause analysis on data quality
  issues" from a retrospective exercise into something that fires while the
  regression is happening, not weeks later in an aggregate report — and it
  separately reports isolated single-point flags (expected occasionally by
  chance even with no real change) versus a sustained multi-point signal, so a
  chart doesn't train its readers to treat every flag as equally urgent.
- **Auditor calibration / coaching tracker** (`src/llm_audit/audit/calibration.py`)
  — tracks one auditor's (or judge's) Cohen's kappa against gold labels batch
  over batch, and raises a coaching flag only once agreement has stayed below
  threshold for a run of consecutive batches — not on a single bad batch, which
  is normal noise. This is the "conduct meta-audits to evaluate auditor
  performance" and "targeted coaching" language from the job posting, made into
  something that runs continuously instead of a one-off review.
- **LLM-judge robustness / red-teaming** (`src/llm_audit/audit/redteam.py`) —
  the judge reads the content it's scoring and its scoring instructions in the
  same context window, so an attacker who controls the judged content can try
  to talk it into a high score regardless of quality. This is a documented,
  active research problem (e.g. "Investigating the Vulnerability of
  LLM-as-a-Judge Architectures to Prompt-Injection Attacks", arXiv:2505.13348,
  reports attack-success rates over 30% against smaller judge models). This
  module applies a set of known injection patterns to a judge, measures the
  resulting score inflation against a clean baseline, and layers in a
  lightweight non-LLM heuristic pre-filter — deliberately not another LLM
  classifier, since the boundary enforcing "don't let injected text change the
  verdict" shouldn't itself be something that can be talked out of enforcing
  it. The suite is honest about the filter's limits: one included attack
  pattern is deliberately left uncaught, because a filter that claimed to
  catch every injection would be overclaiming exactly the way this whole
  project argues against. If the judge itself can be gamed, none of the
  sampling math, control-chart math, or kappa math above is auditing a score
  that means what it claims to mean — this closes that gap rather than leaving
  it as an acknowledged limitation.
- **Demo dashboard** (`scripts/generate_dashboard.py` → `reports/demo_dashboard.html`)
  — a self-contained HTML report built from a seeded synthetic 14-week scenario
  (a real quality incident in weeks 8-10, plus an auditor whose calibration
  degrades over time) that runs all four tools above end to end and renders the
  control chart, the calibration trend, an SPRT comparison against a fixed
  sample size, and the red-team results (attack success rate before and after
  the heuristic filter). Regenerate it with `python scripts/generate_dashboard.py`.
- **Tests** (`tests/`, 73 tests) — every module has unit tests, including a
  known-reference-value check for Cohen's kappa and for Cochran's formula. CI
  runs on 3.10/3.11/3.12 with no API key configured, on purpose.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run the test suite — no API key required, nothing touches the network:
pytest -v

# Generate the adaptive-quality-control demo dashboard (p-chart, calibration
# trend, SPRT vs. fixed sample) from a seeded synthetic scenario — no API key
# needed, this doesn't call the judge:
python scripts/generate_dashboard.py   # writes reports/demo_dashboard.html

# Run the real end-to-end demo against the Anthropic API:
cp .env.example .env   # then fill in ANTHROPIC_API_KEY
python scripts/run_audit_demo.py

# Or serve the API:
uvicorn llm_audit.api.main:app --reload
```

### Example: sizing and drawing a sample

```python
from llm_audit.sampling import cochran_sample_size, stratified_sample

n = cochran_sample_size(population_size=50_000, confidence_level=0.95, margin_of_error=0.03)
# n = 1,045 — audit ~2% of the population instead of all 50,000 items,
# and still know the true pass rate within +/-3 points, 95% of the time.

sample = stratified_sample(items, strata_key=lambda x: x.category, sample_size=n)
```

### Example: running an audit

```python
from llm_audit.judge.anthropic_judge import AnthropicJudge
from llm_audit.judge.rubric import load_rubric
from llm_audit.audit.pipeline import AuditPipeline

rubric = load_rubric("rubrics/helpfulness.yaml")
pipeline = AuditPipeline(judge=AnthropicJudge(), rubric=rubric)
output = pipeline.run(population=items, confidence_level=0.95, margin_of_error=0.05)

print(output["summary"]["mean_weighted_score"])
print(output["summary"]["weakest_criterion"])       # root-cause signal
print(output["summary"].get("meta_audit"))           # judge-vs-gold agreement, if gold labels present
```

## Design decisions worth calling out

- **Dependency-injected judge client.** `AnthropicJudge(client=...)` accepts
  anything with a `.create(**kwargs)` method matching the Anthropic SDK's
  `messages.create` surface. Production code doesn't pass one and gets a real
  `anthropic.Anthropic()` client; tests pass a fake one returning fixture
  responses. This is the same pattern used for any external-service integration
  that needs to stay testable in CI without secrets.
- **Strict JSON contract with the judge, not free text.** The judge is
  instructed to return exactly the rubric's criteria as a JSON object; a
  response that doesn't match — wrong criteria, out-of-scale score, not valid
  JSON at all — raises `JudgeParseError` instead of silently corrupting an audit
  run with a bad score.
- **Weighted, not averaged, scoring.** Rubric criteria carry different weights
  (e.g. relevance and completeness matter more than tone for a helpfulness
  rubric), and the rubric model refuses to load if weights don't sum to ~1.0.
- **Proportional stratified sampling, not pure random sampling.** A population
  that's 95% one category and 5% another will, under pure random sampling,
  frequently draw zero items from the minority category. Stratified sampling
  guarantees every non-empty category gets a proportional share.
- **Meta-audit is generic, not judge-specific.** `evaluate_auditor_performance()`
  takes two `{item_id: label}` dicts — it doesn't care whether one side came
  from an LLM judge or a human auditor. The same function that checks "does the
  judge agree with gold?" also answers "does this specific human auditor agree
  with gold?", which is the actual meta-audit use case described in a
  quality-auditing role: evaluating auditor performance and flagging cases for
  coaching.

## What this is not

This is a portfolio project built to demonstrate the mechanics of an
LLM-as-a-Judge / quality-auditing system, not a production system and not a
claim of prior professional experience with LLM evaluation — the sample dataset
is synthetic, the rubrics are a reasonable starting point rather than a
validated production standard, and the control-chart/calibration/red-team
scenarios in the demo dashboard are seeded simulations against a demo judge,
not live audit data or a live attack against the real Anthropic-backed judge.
The heuristic prompt-injection filter is a demonstration of the defense-in-
depth pattern, not a production-grade content-security classifier — it's
regex-based, it's tested against only the known patterns in its own suite, and
the demo is explicit that one of those patterns is left uncaught on purpose. A
real deployment would need things this project doesn't attempt: a stronger,
continuously-updated injection classifier, a real (not synthetic) feed of
batches into the control chart and calibration tracker, human-in-the-loop
review queues, and much larger-scale storage than a single SQLite file.

## Project layout

```
src/llm_audit/
  judge/       rubric loading + validation, Judge interface, AnthropicJudge
  sampling/    Cochran's formula, stratified/random sampling, SPRT (sequential.py)
  audit/       pipeline orchestration, agreement metrics, meta-audit, reporting,
               control_chart.py (SPC / drift detection), calibration.py (coaching),
               redteam.py (prompt-injection red-teaming + heuristic defense)
  storage/     SQLAlchemy models + session management
  api/         FastAPI service
rubrics/       versioned YAML rubric definitions
data/          synthetic sample dataset for the CLI demo
tests/         73 tests; judge tests use a fake client, no network/API key needed
scripts/       run_audit_demo.py — real end-to-end run against the Anthropic API
               generate_dashboard.py — builds reports/demo_dashboard.html
reports/       demo_dashboard.html (generated, self-contained)
docker/        Dockerfile + docker-compose.yml
.github/workflows/ci.yml
```
