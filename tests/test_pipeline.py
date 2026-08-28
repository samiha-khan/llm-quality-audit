"""End-to-end pipeline test using a lightweight in-repo fake Judge (not
AnthropicJudge) so this test exercises sampling -> scoring -> persistence
-> summarization -> meta-audit without touching network or SDK parsing
concerns, which are already covered by test_judge_mocked.py.
"""
from __future__ import annotations

from llm_audit.audit.pipeline import AuditPipeline
from llm_audit.audit.report import generate_report
from llm_audit.judge.base import Item, Judge, JudgeResult
from llm_audit.judge.rubric import Rubric
from llm_audit.storage.db import get_session
from llm_audit.storage.models import AuditRunRecord, JudgeResultRecord


class FakeJudge(Judge):
    """Echoes each item's gold_label as its 'judged' score, except for a
    fixed set of item ids where it deliberately disagrees — giving the
    meta-audit something real to detect."""

    def __init__(self, disagree_on: set[str] | None = None):
        self.disagree_on = disagree_on or set()

    def score(self, item: Item, rubric: Rubric) -> JudgeResult:
        assert item.gold_label is not None, "FakeJudge requires gold_label on every test item"
        scores = dict(item.gold_label)
        if item.id in self.disagree_on:
            # push every criterion to the opposite end of the scale
            scores = {k: rubric.scale_max + rubric.scale_min - v for k, v in scores.items()}
        return JudgeResult(
            item_id=item.id,
            rubric_id=rubric.id,
            scores=scores,
            weighted_score=rubric.weighted_score(scores),
            rationale="fake judge echoing gold label" + (" (flipped)" if item.id in self.disagree_on else ""),
            model="fake-judge-v1",
        )


def test_pipeline_runs_end_to_end_without_persistence(sample_items, helpfulness_rubric):
    judge = FakeJudge()
    pipeline = AuditPipeline(judge=judge, rubric=helpfulness_rubric, session=None)

    output = pipeline.run(population=sample_items, sample_size=len(sample_items))

    assert output["audit_run_id"] is None  # no session -> nothing persisted
    assert output["sample_size"] == len(sample_items)
    assert output["summary"]["n_scored"] == len(sample_items)
    assert 0.0 <= output["summary"]["mean_weighted_score"] <= 1.0
    assert output["summary"]["weakest_criterion"] in helpfulness_rubric.criterion_names()


def test_pipeline_meta_audit_detects_planted_disagreement(sample_items, helpfulness_rubric):
    # a4's gold scores (5, 4, 4, 2) contain no midpoint value (3), so
    # flipping every criterion around the scale midpoint is guaranteed to
    # change every one of them — a clean, unambiguous planted disagreement.
    judge = FakeJudge(disagree_on={"a4"})
    pipeline = AuditPipeline(judge=judge, rubric=helpfulness_rubric, session=None)

    output = pipeline.run(population=sample_items, sample_size=len(sample_items))
    meta = output["summary"]["meta_audit"]

    for criterion_result in meta.values():
        ids = {d["item_id"] for d in criterion_result["disagreements"]}
        # a4 was flipped on every criterion, so it must show up as a
        # disagreement everywhere; kappa should be well below 1.0
        assert "a4" in ids
        assert criterion_result["cohens_kappa"] < 1.0


def test_pipeline_persists_audit_run_and_results(tmp_path, sample_items, helpfulness_rubric):
    db_url = f"sqlite:///{tmp_path}/test_audit.db"
    judge = FakeJudge()

    with get_session(db_url) as session:
        pipeline = AuditPipeline(judge=judge, rubric=helpfulness_rubric, session=session)
        output = pipeline.run(population=sample_items, sample_size=len(sample_items))
        run_id = output["audit_run_id"]

    assert run_id is not None

    with get_session(db_url) as session:
        run = session.get(AuditRunRecord, run_id)
        assert run is not None
        assert run.rubric_id == helpfulness_rubric.id
        assert run.sample_size == len(sample_items)

        results = session.query(JudgeResultRecord).filter_by(audit_run_id=run_id).all()
        assert len(results) == len(sample_items)


def test_report_renders_without_error(sample_items, helpfulness_rubric):
    judge = FakeJudge(disagree_on={"a5"})
    pipeline = AuditPipeline(judge=judge, rubric=helpfulness_rubric, session=None)
    output = pipeline.run(population=sample_items, sample_size=len(sample_items))

    report = generate_report(helpfulness_rubric.name, output)

    assert "Audit Report" in report
    assert "Meta-audit" in report
    assert helpfulness_rubric.name in report
