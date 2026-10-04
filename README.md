# LLM Quality Audit

An LLM-as-a-Judge quality-auditing framework: rubric-driven scoring, statistically
sized sampling, inter-rater agreement, and meta-audit / root-cause reporting for
LLM training and evaluation data.

Built as a portfolio project that mirrors the core responsibilities of applied
science / quality-auditing roles focused on LLM evaluation: designing auditing
frameworks and SOPs, building LLM-as-a-Judge systems with evaluation rubrics,
applying statistical sampling methodology, running meta-audits of auditor/judge
performance, and doing root-cause analysis on quality issues.

## Why this exists

Auditing 100% of a large data collection workflow's output isn't feasible, and
manual auditing alone doesn't scale. This project is a small, working version of
the standard pattern used to solve that: define what "good" means as an explicit,
weighted rubric, draw a statistically defensible sample instead of everything,
score it with an LLM judge, and continuously check the judge itself against a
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

- **Rubrics** (`rubrics/*.yaml`). Four versioned, weighted rubrics (helpfulness,
  factual accuracy / groundedness, safety, instruction-following), validated with
  Pydantic so a rubric whose weights don't sum to 1.0 fails to load.
- **LLM-as-a-Judge** (`src/llm_audit/judge/anthropic_judge.py`). Calls the real
  Anthropic API, asks for strict JSON, and validates the response against the
  rubric's criteria before accepting it. The client is dependency-injected, so
  the test suite verifies prompt construction and response parsing (valid JSON,
  markdown-fenced JSON, missing criteria, out-of-range scores, non-JSON output)
  without any network access or API key.
- **Statistical sampling** (`src/llm_audit/sampling/sampler.py`). Cochran's
  formula with finite-population correction to size a sample from a confidence
  level and margin of error, plus proportional stratified sampling so a minority
  category in the population isn't dropped from the audit entirely.
- **Inter-rater agreement and meta-audit** (`src/llm_audit/audit/agreement.py`,
  `meta_audit.py`). Cohen's kappa (chance-corrected agreement) and percent
  agreement, plus a meta-audit that compares the judge's (or an auditor's) labels
  against gold-standard labels and ranks disagreements by size for coaching/review.
- **Audit pipeline** (`src/llm_audit/audit/pipeline.py`). Orchestrates sample,
  score, persist, summarize; surfaces the weakest-scoring criterion as a
  root-cause signal, and runs the meta-audit automatically whenever sampled items
  carry gold labels.
- **Storage** (`src/llm_audit/storage/`). SQLAlchemy models for items, judge
  results, and audit runs; SQLite by default, swap `DATABASE_URL` for Postgres
  with no code changes.
- **API** (`src/llm_audit/api/`). A small FastAPI service (`GET /rubrics`,
  `POST /audit/run`) so the pipeline can be triggered over HTTP, not just the CLI.
- **Sequential sampling / SPRT** (`src/llm_audit/sampling/sequential.py`).
  Wald's Sequential Probability Ratio Test as an alternative to a fixed Cochran
  sample. Audits one item at a time and stops once the evidence supports a
  decision at the chosen alpha/beta, instead of always auditing a fixed n. A
  clearly good or bad batch resolves in a handful of items; a borderline one
  runs longer.
- **Statistical process control / drift detection**
  (`src/llm_audit/audit/control_chart.py`). A Shewhart p-chart over successive
  audit batches, with per-batch control limits and Western Electric Rules 1
  (single point beyond 3-sigma) and 2 (2-of-3 consecutive points beyond
  2-sigma). Reports isolated single-point flags separately from a sustained
  multi-point signal.
- **Auditor calibration / coaching tracker** (`src/llm_audit/audit/calibration.py`).
  Cohen's kappa vs. gold labels batch over batch, with a coaching flag only after
  a run of consecutive low-agreement batches, not a single one.
- **LLM-judge robustness / red-teaming** (`src/llm_audit/audit/redteam.py`).
  A judge reads the content it's scoring and its instructions in the same
  context window, so injected text can try to push the score up (arXiv:2505.13348
  reports over 30% attack-success rates against smaller judge models on this
  setup). Applies known injection patterns to a judge, measures score inflation
  against a clean baseline, and layers a non-LLM heuristic pre-filter. One attack
  pattern is deliberately left uncaught rather than claiming full coverage.
- **Demo dashboard** (`scripts/generate_dashboard.py` builds
  `reports/demo_dashboard.html`). A self-contained HTML report built from a
  seeded synthetic 14-week scenario (a quality incident in weeks 8-10, plus an
  auditor whose calibration degrades over time) that runs all four tools above
  end to end: the control chart, the calibration trend, an SPRT comparison
  against a fixed sample size, and the red-team results. Regenerate it with
  `python scripts/generate_dashboard.py`.
- **Tests** (`tests/`, 73 tests). Every module has unit tests, including a
  known-reference-value check for Cohen's kappa and for Cochran's formula. CI
  runs on 3.10/3.11/3.12 with no API key configured, on purpose.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run the test suite. No API key required, nothing touches the network:
pytest -v

# Generate the adaptive-quality-control demo dashboard (p-chart, calibration
# trend, SPRT vs. fixed sample) from a seeded synthetic scenario. No API key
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
# n = 1,045: audit about 2% of the population instead of all 50,000 items,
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

## Does the kappa math hold up on real data, not just synthetic fixtures

Everything above runs against the synthetic sample dataset and a seeded demo scenario. `scripts/validate_against_mt_bench.py` checks something different: whether this project's own `evaluate_auditor_performance()` (the exact function the meta-audit pipeline uses) produces sane, real-world numbers when pointed at real human and real LLM-judge votes instead of synthetic ones, no API key required.

It downloads `lmsys/mt_bench_human_judgments` (Hugging Face, CC-BY-4.0, no auth) and compares GPT-4-as-judge's pairwise verdicts against real human votes on the same model comparisons, and separately compares two pools of real humans (paper authors vs. hired experts) against each other as a human-vs-human baseline. Results, recomputed independently and saved to `scripts/mt_bench_validation_results.json`:

| Comparison | n | % agreement | Cohen's kappa | Zheng et al. 2023 reports |
|---|---|---|---|---|
| GPT-4 judge vs. human, non-tie votes | 1,118 | 85.6% | 0.471 (moderate) | 85% |
| Human (author) vs. human (expert), non-tie | 191 | 85.3% | 0.707 (substantial) | 81% |

The percent-agreement numbers land close to what the original MT-Bench paper (arXiv:2306.05685, Table 5) reports for the same two comparisons, which is a real, checkable signal that this project's from-scratch agreement code isn't quietly wrong. Kappa tells a more careful story than percent agreement alone: on the GPT-4-vs-human slice, one option (`model_b`) was picked in about 82% of comparisons, so a lot of the raw agreement is from both sides defaulting to the popular answer, and kappa's chance-correction drops accordingly. This is exactly the gap the project's rubric already warns about in `kappa_interpretation()` (0.47 lands in "moderate," not "almost perfect," despite 86% raw agreement) and is why meta-audits in this project report both numbers instead of only the flattering one.

Run it yourself (needs `pip install pandas pyarrow`, not a core dependency of the package):

```bash
python scripts/validate_against_mt_bench.py
```

## Design decisions

- **Dependency-injected judge client.** `AnthropicJudge(client=...)` accepts
  anything with a `.create(**kwargs)` method matching the Anthropic SDK's
  `messages.create` surface. Production code doesn't pass one and gets a real
  `anthropic.Anthropic()` client; tests pass a fake one returning fixture
  responses. Same pattern as any external-service integration that needs to
  stay testable in CI without secrets.
- **Strict JSON contract with the judge, not free text.** The judge is
  instructed to return exactly the rubric's criteria as a JSON object. A
  response that doesn't match (wrong criteria, out-of-scale score, not valid
  JSON at all) raises `JudgeParseError` instead of silently corrupting an audit
  run with a bad score.
- **Weighted, not averaged, scoring.** Rubric criteria carry different weights
  (relevance and completeness matter more than tone for a helpfulness rubric,
  for example), and the rubric model refuses to load if weights don't sum to
  about 1.0.
- **Proportional stratified sampling, not pure random sampling.** A population
  that's 95% one category and 5% another will, under pure random sampling,
  frequently draw zero items from the minority category. Stratified sampling
  guarantees every non-empty category gets a proportional share.
- **Meta-audit is generic, not judge-specific.** `evaluate_auditor_performance()`
  takes two `{item_id: label}` dicts; it doesn't care whether one side came
  from an LLM judge or a human auditor. The same function that checks whether
  the judge agrees with gold also checks whether a specific human auditor
  agrees with gold, which is the actual meta-audit use case in a
  quality-auditing role.

## What this is not

A portfolio project demonstrating the mechanics of an LLM-as-a-Judge /
quality-auditing system, not a production system. The sample dataset is
synthetic, the rubrics are a starting point rather than a validated
production standard, and the control-chart/calibration/red-team scenarios in
the demo dashboard run against a seeded scenario and a demo judge, not live
audit data. The agreement/meta-audit math itself (`evaluate_auditor_performance()`,
Cohen's kappa) is the one piece checked against real external data rather
than only synthetic fixtures; see "Does the kappa math hold up on real
data" above. The actual `AnthropicJudge` scoring path, which needs a real
API key and real spend, is not covered by that check and is still only
exercised against fixture responses in the test suite. The heuristic prompt-injection filter is regex-based, tested
against only the known patterns in its own suite, and doesn't claim full
coverage. A real deployment would still need a stronger, continuously updated
injection classifier, a live feed of batches into the control chart and
calibration tracker, human-in-the-loop review queues, and larger-scale
storage than a single SQLite file.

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
scripts/       run_audit_demo.py: real end-to-end run against the Anthropic API
               generate_dashboard.py: builds reports/demo_dashboard.html
               validate_against_mt_bench.py: agreement code vs. real MT-Bench
               human/GPT-4-judge votes, zero API cost (pip install .[validation])
reports/       demo_dashboard.html (generated, self-contained)
docker/        Dockerfile + docker-compose.yml
.github/workflows/ci.yml
```
