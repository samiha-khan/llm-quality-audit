"""Tracks a single auditor's (or a judge configuration's) agreement with
gold labels across successive batches, and flags when it's time for a
coaching conversation — the "meta-audits to evaluate auditor performance"
and "targeted coaching to uplift overall quality capabilities" pieces of
the role, made continuous instead of a one-off snapshot.
"""
from __future__ import annotations

from dataclasses import dataclass

from .agreement import cohens_kappa, kappa_interpretation


@dataclass
class CalibrationPoint:
    label: str  # e.g. a date or batch id
    n_items: int
    kappa: float
    interpretation: str
    needs_coaching: bool
    reason: str = ""


def track_calibration(
    batches: list[tuple[str, dict[str, int], dict[str, int]]],
    threshold: float = 0.40,
    min_consecutive_low: int = 2,
) -> list[CalibrationPoint]:
    """Compute kappa-vs-gold for each batch and flag coaching triggers.

    Args:
        batches: list of (label, auditor_labels, gold_labels) tuples, one
            per time window/batch, each a {item_id: label} dict pair.
        threshold: kappa below this on a batch counts as "low" (default
            0.40 is the conventional fair/moderate boundary).
        min_consecutive_low: how many consecutive low batches trigger a
            coaching flag — one bad batch is noise; a streak is a pattern.
    """
    points: list[CalibrationPoint] = []
    consecutive_low = 0

    for label, auditor_labels, gold_labels in batches:
        shared = sorted(set(auditor_labels) & set(gold_labels))
        if not shared:
            raise ValueError(f"batch '{label}': auditor and gold labels share no item ids")
        a = [auditor_labels[i] for i in shared]
        g = [gold_labels[i] for i in shared]
        kappa = cohens_kappa(a, g)
        is_low = kappa < threshold
        consecutive_low = consecutive_low + 1 if is_low else 0

        needs_coaching = False
        reason = ""
        if consecutive_low >= min_consecutive_low:
            needs_coaching = True
            reason = (
                f"kappa below {threshold} for {consecutive_low} consecutive batches "
                f"(latest: {kappa:.3f})"
            )
        elif is_low:
            reason = f"kappa {kappa:.3f} below {threshold} this batch (not yet a streak)"

        points.append(
            CalibrationPoint(
                label=label,
                n_items=len(shared),
                kappa=round(kappa, 4),
                interpretation=kappa_interpretation(kappa),
                needs_coaching=needs_coaching,
                reason=reason,
            )
        )

    return points
