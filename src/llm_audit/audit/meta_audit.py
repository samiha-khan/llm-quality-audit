"""Meta-auditing: evaluating an auditor's (or the judge's) performance
against gold-standard labels, and surfacing the specific disagreements a
quality lead would use for targeted coaching.
"""
from __future__ import annotations

from typing import Any

from .agreement import cohens_kappa, confusion_matrix, kappa_interpretation, percent_agreement


def evaluate_auditor_performance(
    auditor_labels: dict[str, int],
    gold_labels: dict[str, int],
) -> dict[str, Any]:
    """Compare one auditor's (or the judge's) per-item labels against a
    gold-standard set on the same items.

    Args:
        auditor_labels: {item_id: label}
        gold_labels: {item_id: label}, must share item ids with auditor_labels.

    Returns a summary dict with accuracy, kappa, a confusion matrix, and
    the specific item ids where the auditor disagreed with gold — the
    starting point for a coaching conversation.
    """
    shared_ids = sorted(set(auditor_labels) & set(gold_labels))
    if not shared_ids:
        raise ValueError("auditor_labels and gold_labels share no item ids")

    a = [auditor_labels[i] for i in shared_ids]
    g = [gold_labels[i] for i in shared_ids]

    kappa = cohens_kappa(a, g)
    disagreements = [
        {"item_id": i, "auditor_label": auditor_labels[i], "gold_label": gold_labels[i]}
        for i in shared_ids
        if auditor_labels[i] != gold_labels[i]
    ]

    return {
        "n_items": len(shared_ids),
        "percent_agreement": round(percent_agreement(a, g), 4),
        "cohens_kappa": round(kappa, 4),
        "kappa_interpretation": kappa_interpretation(kappa),
        "confusion_matrix": {str(k): dict(v) for k, v in confusion_matrix(a, g).items()},
        "disagreements": disagreements,
        "disagreement_rate": round(len(disagreements) / len(shared_ids), 4),
    }


def coaching_flags(meta_audit_result: dict[str, Any], top_n: int = 5) -> list[dict[str, Any]]:
    """Rank disagreements by the size of the gap between auditor and gold
    label — the cases most worth a 1:1 coaching conversation, rather than
    every minor off-by-one disagreement."""
    disagreements = meta_audit_result.get("disagreements", [])
    ranked = sorted(
        disagreements,
        key=lambda d: abs(d["auditor_label"] - d["gold_label"]),
        reverse=True,
    )
    return ranked[:top_n]
