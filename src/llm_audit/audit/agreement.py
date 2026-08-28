"""Inter-rater agreement metrics.

Used two ways in this project:
  1. Judge vs. gold label — does the LLM-as-a-Judge agree with a trusted
     human-labeled set closely enough to trust it on unlabeled data?
  2. Auditor vs. gold label — the meta-audit use case: how well does a
     given human auditor's labeling match ground truth? (see meta_audit.py)
"""
from __future__ import annotations

from collections import Counter
from typing import Hashable, Sequence


def percent_agreement(labels_a: Sequence[Hashable], labels_b: Sequence[Hashable]) -> float:
    if len(labels_a) != len(labels_b):
        raise ValueError("label sequences must be the same length")
    if not labels_a:
        raise ValueError("cannot compute agreement on empty sequences")
    matches = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    return matches / len(labels_a)


def cohens_kappa(labels_a: Sequence[Hashable], labels_b: Sequence[Hashable]) -> float:
    """Cohen's kappa: agreement between two raters, corrected for the
    agreement expected by chance alone. Standard interpretation bands
    (Landis & Koch, 1977): <0 poor, 0.00-0.20 slight, 0.21-0.40 fair,
    0.41-0.60 moderate, 0.61-0.80 substantial, 0.81-1.00 almost perfect.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError("label sequences must be the same length")
    n = len(labels_a)
    if n == 0:
        raise ValueError("cannot compute kappa on empty sequences")

    categories = sorted(set(labels_a) | set(labels_b), key=str)
    idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)

    confusion = [[0] * k for _ in range(k)]
    for a, b in zip(labels_a, labels_b):
        confusion[idx[a]][idx[b]] += 1

    observed_agreement = sum(confusion[i][i] for i in range(k)) / n

    row_totals = [sum(row) / n for row in confusion]
    col_totals = [sum(confusion[i][j] for i in range(k)) / n for j in range(k)]
    expected_agreement = sum(row_totals[i] * col_totals[i] for i in range(k))

    if expected_agreement == 1:
        # every rating fell in one category for both raters — agreement
        # is trivially perfect and chance-agreement is undefined-by-zero
        return 1.0

    return (observed_agreement - expected_agreement) / (1 - expected_agreement)


def confusion_matrix(
    labels_a: Sequence[Hashable], labels_b: Sequence[Hashable]
) -> dict[Hashable, Counter]:
    """Row-labeled confusion matrix: {label_a: Counter({label_b: count})}."""
    matrix: dict[Hashable, Counter] = {}
    for a, b in zip(labels_a, labels_b):
        matrix.setdefault(a, Counter())[b] += 1
    return matrix


def kappa_interpretation(kappa: float) -> str:
    if kappa < 0:
        return "poor (worse than chance)"
    if kappa <= 0.20:
        return "slight"
    if kappa <= 0.40:
        return "fair"
    if kappa <= 0.60:
        return "moderate"
    if kappa <= 0.80:
        return "substantial"
    return "almost perfect"
