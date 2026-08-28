"""A p-chart (proportion control chart) for tracking audit pass rate
across successive batches — the standard statistical-process-control tool
for catching a quality regression as it happens, rather than noticing it
weeks later in an aggregate report. This is what "root cause analysis on
data quality issues" looks like *before* the root-cause investigation:
the chart is what tells you there's something to investigate, and when
it started.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class BatchResult:
    label: str  # e.g. a date, a batch id, a model/prompt version
    n: int
    n_pass: int

    @property
    def p(self) -> float:
        return self.n_pass / self.n if self.n else 0.0


@dataclass
class ControlChartPoint:
    label: str
    p: float
    n: int
    center_line: float
    ucl: float
    lcl: float
    out_of_control: bool
    flags: list[str]


def build_p_chart(batches: list[BatchResult]) -> list[ControlChartPoint]:
    """Standard Shewhart p-chart: center line is the pooled pass rate
    across all batches; control limits are +/-3 sigma, computed per-batch
    since batch sizes can differ (a smaller batch gets wider limits — it's
    inherently noisier, so it shouldn't be flagged as easily)."""
    if not batches:
        raise ValueError("batches is empty")

    total_n = sum(b.n for b in batches)
    total_pass = sum(b.n_pass for b in batches)
    if total_n == 0:
        raise ValueError("all batches have n=0")
    p_bar = total_pass / total_n

    points: list[ControlChartPoint] = []
    for b in batches:
        sigma = math.sqrt(p_bar * (1 - p_bar) / b.n) if b.n else 0.0
        ucl = min(1.0, p_bar + 3 * sigma)
        lcl = max(0.0, p_bar - 3 * sigma)
        points.append(
            ControlChartPoint(
                label=b.label, p=b.p, n=b.n, center_line=p_bar, ucl=ucl, lcl=lcl,
                out_of_control=False, flags=[],
            )
        )

    _apply_western_electric_rules(points, p_bar)
    return points


def _apply_western_electric_rules(points: list[ControlChartPoint], center: float) -> None:
    """Rule 1: a single point beyond the 3-sigma control limits.
    Rule 2: the current point, plus at least one other point in its
    trailing window of 3, both beyond 2-sigma on the same side. Both are
    standard SPC heuristics for catching a shift — rule 1 catches a
    sudden, large break; rule 2 catches a smaller but sustained drift
    that no single point would trigger on its own.

    Rule 2 requires the point itself to be beyond 2-sigma, not merely to
    sit next to earlier points that were — otherwise a point that has
    already recovered gets flagged purely for neighboring an incident,
    which is a false read on "is this point a quality problem."
    """
    two_sigma_hi = [pt.center_line + (2 / 3) * (pt.ucl - pt.center_line) for pt in points]
    two_sigma_lo = [pt.center_line - (2 / 3) * (pt.center_line - pt.lcl) for pt in points]

    for pt in points:
        if pt.p > pt.ucl or pt.p < pt.lcl:
            pt.flags.append("rule1_beyond_3sigma")

    for i, pt in enumerate(points):
        self_above = pt.p > two_sigma_hi[i]
        self_below = pt.p < two_sigma_lo[i]
        if not (self_above or self_below):
            continue
        window_idx = range(max(0, i - 2), i + 1)
        above = sum(1 for j in window_idx if points[j].p > two_sigma_hi[j])
        below = sum(1 for j in window_idx if points[j].p < two_sigma_lo[j])
        if (self_above and above >= 2) or (self_below and below >= 2):
            pt.flags.append("rule2_two_of_three_beyond_2sigma")

    for pt in points:
        pt.out_of_control = bool(pt.flags)
