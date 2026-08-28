#!/usr/bin/env python3
"""End-to-end CLI demo: load the sample dataset, size and draw a
stratified audit sample, run it through the real Anthropic judge, and
print a Markdown report.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...   # or put it in a .env file
    python scripts/run_audit_demo.py [--rubric helpfulness_v1] [--confidence 0.95] [--margin 0.10]

This intentionally does NOT fall back to a mock judge: the point of this
script is to demonstrate the real LLM-as-a-Judge path end to end. For a
network-free demonstration of the same logic, run the test suite instead
(`pytest`), which exercises every component via dependency injection.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO_ROOT / ".env")

from llm_audit.audit.pipeline import AuditPipeline  # noqa: E402
from llm_audit.audit.report import generate_report  # noqa: E402
from llm_audit.judge.anthropic_judge import AnthropicJudge  # noqa: E402
from llm_audit.judge.base import Item  # noqa: E402
from llm_audit.judge.rubric import load_rubrics_dir  # noqa: E402
from llm_audit.storage.db import get_session  # noqa: E402


def load_dataset(path: Path) -> list[Item]:
    items = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(Item(**json.loads(line)))
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rubric", default="helpfulness_v1")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--margin", type=float, default=0.15, help="Wider default margin so the demo dataset's small size still yields a legible sample.")
    parser.add_argument("--dataset", default=str(REPO_ROOT / "data" / "sample_dataset.jsonl"))
    parser.add_argument("--db", default=f"sqlite:///{REPO_ROOT / 'audit.db'}")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "ANTHROPIC_API_KEY is not set. Export it or add it to a .env file "
            "(see .env.example) and try again.\n\n"
            "To see the same pipeline run end-to-end without an API key, run "
            "`pytest` instead — the test suite exercises this exact code path "
            "with a dependency-injected fake judge.",
            file=sys.stderr,
        )
        return 1

    rubrics = load_rubrics_dir(REPO_ROOT / "rubrics")
    rubric = rubrics.get(args.rubric)
    if rubric is None:
        print(f"Unknown rubric '{args.rubric}'. Available: {sorted(rubrics)}", file=sys.stderr)
        return 1

    population = load_dataset(Path(args.dataset))
    print(f"Loaded {len(population)} items from {args.dataset}")

    judge = AnthropicJudge()

    with get_session(args.db) as session:
        pipeline = AuditPipeline(judge=judge, rubric=rubric, session=session)
        output = pipeline.run(
            population=population,
            confidence_level=args.confidence,
            margin_of_error=args.margin,
        )

    print(generate_report(rubric.name, output))
    print(f"\nAudit run persisted to {args.db} (run id {output['audit_run_id']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
