"""FastAPI service exposing the audit pipeline.

Run with: uvicorn llm_audit.api.main:app --reload
Requires ANTHROPIC_API_KEY in the environment for /audit/run to actually
call the judge (see .env.example) — every other endpoint works without one.
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException

from ..audit.pipeline import AuditPipeline
from ..audit.report import generate_report
from ..judge.anthropic_judge import AnthropicJudge
from ..judge.base import Item
from ..judge.rubric import load_rubrics_dir
from ..storage.db import get_session
from .schemas import AuditRequest, RubricOut

RUBRICS_DIR = Path(__file__).resolve().parents[3] / "rubrics"

app = FastAPI(
    title="LLM Quality Audit API",
    description=(
        "LLM-as-a-Judge quality auditing service: rubric-driven scoring, "
        "statistical sampling, and meta-audit reporting."
    ),
    version="0.1.0",
)

_rubrics = load_rubrics_dir(RUBRICS_DIR)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/rubrics", response_model=list[RubricOut])
def list_rubrics() -> list[RubricOut]:
    return [
        RubricOut(
            id=r.id,
            name=r.name,
            description=r.description,
            task_type=r.task_type,
            criteria=r.criterion_names(),
        )
        for r in _rubrics.values()
    ]


@app.post("/audit/run")
def run_audit(req: AuditRequest) -> dict:
    rubric = _rubrics.get(req.rubric_id)
    if rubric is None:
        raise HTTPException(404, f"Unknown rubric_id '{req.rubric_id}'. See GET /rubrics.")

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(
            503,
            "ANTHROPIC_API_KEY is not configured on this server, so the judge "
            "backend can't be reached. Set it in the environment and restart.",
        )

    items = [Item(**i.model_dump()) for i in req.items]
    judge = AnthropicJudge()

    with get_session() as session:
        pipeline = AuditPipeline(judge=judge, rubric=rubric, session=session)
        output = pipeline.run(
            population=items,
            sample_size=req.sample_size,
            confidence_level=req.confidence_level,
            margin_of_error=req.margin_of_error,
            pass_threshold=req.pass_threshold,
        )

    return {
        "audit_run_id": output["audit_run_id"],
        "sample_size": output["sample_size"],
        "summary": output["summary"],
        "report_markdown": generate_report(rubric.name, output),
    }
