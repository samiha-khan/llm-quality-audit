"""The audit pipeline: sample -> judge -> persist -> summarize -> (optional) meta-audit.

This is the orchestration layer a "day in the life" of this role would
actually run: point it at a population of items, get back a sized,
stratified sample, a scored result set, aggregate quality metrics, and —
when gold labels are present — a meta-audit of how well the judge tracks
ground truth.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Optional

from sqlalchemy.orm import Session

from ..judge.base import Item, Judge, JudgeResult
from ..judge.rubric import Rubric
from ..sampling.sampler import cochran_sample_size, stratified_sample
from ..storage.models import AuditRunRecord, ItemRecord, JudgeResultRecord
from .meta_audit import coaching_flags, evaluate_auditor_performance


class AuditPipeline:
    def __init__(self, judge: Judge, rubric: Rubric, session: Optional[Session] = None):
        self.judge = judge
        self.rubric = rubric
        self.session = session

    def run(
        self,
        population: list[Item],
        sample_size: Optional[int] = None,
        confidence_level: float = 0.95,
        margin_of_error: float = 0.05,
        pass_threshold: float = 0.7,
    ) -> dict:
        if not population:
            raise ValueError("population is empty")

        n = sample_size or cochran_sample_size(
            population_size=len(population),
            confidence_level=confidence_level,
            margin_of_error=margin_of_error,
        )
        sample = stratified_sample(
            population, strata_key=lambda it: it.category or "uncategorized", sample_size=n
        )

        results: list[JudgeResult] = self.judge.score_batch(sample, self.rubric)

        summary = self._summarize(sample, results, pass_threshold)

        gold_present = {it.id: it.gold_label for it in sample if it.gold_label}
        if gold_present:
            summary["meta_audit"] = self._meta_audit(results, gold_present)

        run_id = None
        if self.session is not None:
            run_id = self._persist(sample, results, n, confidence_level, margin_of_error, summary)

        return {"audit_run_id": run_id, "sample_size": n, "results": results, "summary": summary}

    def _summarize(self, sample: list[Item], results: list[JudgeResult], pass_threshold: float) -> dict:
        by_criterion: dict[str, list[int]] = defaultdict(list)
        for r in results:
            for name, score in r.scores.items():
                by_criterion[name].append(score)

        criterion_means = {
            name: round(sum(scores) / len(scores), 3) for name, scores in by_criterion.items()
        }
        weighted_scores = [r.weighted_score for r in results]
        pass_count = sum(1 for s in weighted_scores if s >= pass_threshold)

        # Root-cause signal: which criterion is dragging scores down the most?
        weakest_criterion = min(criterion_means, key=criterion_means.get) if criterion_means else None

        worst_items = sorted(
            zip(sample, results), key=lambda pair: pair[1].weighted_score
        )[: min(5, len(results))]

        return {
            "n_scored": len(results),
            "mean_weighted_score": round(sum(weighted_scores) / len(weighted_scores), 4),
            "pass_rate": round(pass_count / len(results), 4),
            "pass_threshold": pass_threshold,
            "criterion_means": criterion_means,
            "weakest_criterion": weakest_criterion,
            "lowest_scoring_items": [
                {
                    "item_id": item.id,
                    "category": item.category,
                    "weighted_score": result.weighted_score,
                    "rationale": result.rationale,
                }
                for item, result in worst_items
            ],
        }

    def _meta_audit(self, results: list[JudgeResult], gold: dict[str, dict[str, int]]) -> dict:
        """Compare the judge's per-criterion labels to gold, criterion by
        criterion — this is the same mechanism you'd use to evaluate a
        human auditor against gold, just with the judge in the auditor
        role."""
        per_criterion = {}
        for criterion in self.rubric.criterion_names():
            judge_labels = {r.item_id: r.scores[criterion] for r in results if r.item_id in gold}
            gold_labels = {
                item_id: g[criterion] for item_id, g in gold.items() if criterion in g and item_id in judge_labels
            }
            if not gold_labels:
                continue
            aligned_judge = {k: v for k, v in judge_labels.items() if k in gold_labels}
            result = evaluate_auditor_performance(aligned_judge, gold_labels)
            result["coaching_flags"] = coaching_flags(result)
            per_criterion[criterion] = result
        return per_criterion

    def _persist(
        self,
        sample: list[Item],
        results: list[JudgeResult],
        n: int,
        confidence_level: float,
        margin_of_error: float,
        summary: dict,
    ) -> int:
        run = AuditRunRecord(
            rubric_id=self.rubric.id,
            population_size=max(n, len(sample)),
            sample_size=n,
            confidence_level=confidence_level,
            margin_of_error=margin_of_error,
            summary=summary,
        )
        self.session.add(run)
        self.session.flush()  # assigns run.id without committing

        for item in sample:
            existing = self.session.get(ItemRecord, item.id)
            if existing is None:
                self.session.add(
                    ItemRecord(
                        id=item.id,
                        prompt=item.prompt,
                        response=item.response,
                        context=item.context,
                        category=item.category,
                        gold_label=item.gold_label,
                        item_metadata=item.metadata,
                    )
                )

        for r in results:
            self.session.add(
                JudgeResultRecord(
                    item_id=r.item_id,
                    audit_run_id=run.id,
                    rubric_id=r.rubric_id,
                    scores=r.scores,
                    weighted_score=r.weighted_score,
                    rationale=r.rationale,
                    model=r.model,
                )
            )

        self.session.flush()
        return run.id
