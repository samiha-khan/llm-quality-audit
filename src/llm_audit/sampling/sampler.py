"""Statistical sampling methodology for audits.

An audit almost never scores 100% of a data collection workflow's output —
that's expensive and slow. Instead it draws a sample sized so that the
observed pass rate estimates the true population pass rate within a
stated margin of error, at a stated confidence level. This module answers
two questions:

  1. How many items do I need to sample? (`cochran_sample_size`)
  2. How do I draw that sample so it represents the population, not just
     whichever category happens to be easiest to grab? (`stratified_sample`)
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Sequence, TypeVar

T = TypeVar("T")

# Two-tailed z-scores for common confidence levels (avoids a scipy
# dependency for something this small and this standard).
_Z_SCORES = {
    0.80: 1.2816,
    0.85: 1.4395,
    0.90: 1.6449,
    0.95: 1.9600,
    0.98: 2.3263,
    0.99: 2.5758,
}


def _z_for_confidence(confidence_level: float) -> float:
    if confidence_level in _Z_SCORES:
        return _Z_SCORES[confidence_level]
    # Closest supported level — good enough for an audit-sizing tool;
    # flag it rather than silently picking something.
    closest = min(_Z_SCORES, key=lambda c: abs(c - confidence_level))
    raise ValueError(
        f"Unsupported confidence_level={confidence_level}. "
        f"Supported: {sorted(_Z_SCORES)}. Closest supported value: {closest}."
    )


def cochran_sample_size(
    population_size: int,
    confidence_level: float = 0.95,
    margin_of_error: float = 0.05,
    p: float = 0.5,
) -> int:
    """Cochran's formula for the sample size needed to estimate a
    population proportion, with finite population correction.

    Args:
        population_size: total number of items in the population being audited.
        confidence_level: e.g. 0.95 for a 95% confidence interval.
        margin_of_error: e.g. 0.05 for a +/-5 percentage point margin.
        p: assumed population proportion (0.5 is the conservative, maximum-variance
           default when you have no prior estimate of the true pass rate).

    Returns:
        The minimum sample size, capped at population_size.
    """
    if population_size <= 0:
        raise ValueError("population_size must be positive")
    if not (0 < margin_of_error < 1):
        raise ValueError("margin_of_error must be in (0, 1)")
    if not (0 < p < 1):
        raise ValueError("p must be in (0, 1)")

    z = _z_for_confidence(confidence_level)
    n0 = (z**2 * p * (1 - p)) / (margin_of_error**2)
    n = n0 / (1 + (n0 - 1) / population_size)  # finite population correction
    return min(population_size, math.ceil(n))


def random_sample(items: Sequence[T], n: int, seed: int = 42) -> list[T]:
    """Simple random sample of size n (or all items, if n >= len(items))."""
    n = min(n, len(items))
    rng = random.Random(seed)
    return rng.sample(list(items), n)


def stratified_sample(
    items: Sequence[T],
    strata_key,
    sample_size: int,
    seed: int = 42,
) -> list[T]:
    """Draw a sample proportionally allocated across strata, so a
    minority category isn't drowned out or dropped entirely.

    Args:
        items: the population.
        strata_key: callable(item) -> hashable stratum label.
        sample_size: total items to draw across all strata.
        seed: RNG seed for reproducibility (auditors need to be able to
            reproduce a sample when a finding is disputed).
    """
    if sample_size >= len(items):
        return list(items)

    rng = random.Random(seed)
    strata: dict = defaultdict(list)
    for item in items:
        strata[strata_key(item)].append(item)

    total = len(items)
    sample: list[T] = []
    remainders: list[tuple[float, object]] = []

    # Proportional (Hamilton-method) allocation: give each stratum its
    # floor share first, then hand out leftover slots to the strata with
    # the largest fractional remainder, so every non-empty stratum with a
    # meaningful share gets at least a shot at representation.
    allocations: dict = {}
    for label, group in strata.items():
        exact_share = sample_size * (len(group) / total)
        allocations[label] = math.floor(exact_share)
        remainders.append((exact_share - math.floor(exact_share), label))

    allocated = sum(allocations.values())
    remainders.sort(key=lambda x: x[0], reverse=True)
    i = 0
    while allocated < sample_size and i < len(remainders):
        label = remainders[i][1]
        if allocations[label] < len(strata[label]):
            allocations[label] += 1
            allocated += 1
        i += 1

    for label, group in strata.items():
        k = min(allocations.get(label, 0), len(group))
        sample.extend(rng.sample(group, k))

    return sample
