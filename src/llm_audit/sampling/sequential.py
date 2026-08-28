"""Sequential auditing via Wald's Sequential Probability Ratio Test (SPRT).

Fixed-size sampling (`cochran_sample_size`) answers "how many items do I
need to look at?" once, up front. SPRT answers a sharper question: "have
I seen enough evidence *yet* to stop?" — and the answer is often "yes,
much sooner than the fixed sample size," when the true pass rate is
clearly on one side of the quality bar. That efficiency gain is the
entire point of using it for an audit: a batch that's obviously fine (or
obviously broken) gets a decision in a handful of items instead of the
full fixed-size sample, freeing audit hours for the batches that are
actually ambiguous.

Reference: A. Wald, "Sequential Tests of Statistical Hypotheses",
Annals of Mathematical Statistics, 1945.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Literal

Decision = Literal["continue", "accept_h0", "accept_h1"]


@dataclass
class SPRTState:
    """H0: true pass rate = p0 (acceptable quality).
    H1: true pass rate = p1 (unacceptable quality), with p1 < p0.

    alpha: producer's risk — probability of rejecting good quality (accepting
        H1) when quality is actually acceptable (H0 true).
    beta: consumer's risk — probability of accepting bad quality (accepting
        H0) when quality is actually unacceptable (H1 true).
    """

    p0: float
    p1: float
    alpha: float = 0.05
    beta: float = 0.10
    max_n: int = 1000

    llr: float = 0.0
    n: int = 0
    n_pass: int = 0
    trace: list[float] = field(default_factory=list)

    def __post_init__(self):
        if not (0 < self.p1 < self.p0 < 1):
            raise ValueError("require 0 < p1 < p0 < 1 (p1 is the worse/failing rate)")
        if not (0 < self.alpha < 1 and 0 < self.beta < 1):
            raise ValueError("alpha and beta must be in (0, 1)")
        # Wald's decision boundaries, in log-likelihood-ratio space.
        self._upper = math.log((1 - self.beta) / self.alpha)  # crossing => accept H1 (reject quality)
        self._lower = math.log(self.beta / (1 - self.alpha))  # crossing => accept H0 (accept quality)
        self._log_pass = math.log(self.p1 / self.p0)
        self._log_fail = math.log((1 - self.p1) / (1 - self.p0))

    def update(self, passed: bool) -> Decision:
        """Feed in one more audited item's pass/fail outcome."""
        self.n += 1
        self.n_pass += int(passed)
        self.llr += self._log_pass if passed else self._log_fail
        self.trace.append(self.llr)

        if self.llr >= self._upper:
            return "accept_h1"
        if self.llr <= self._lower:
            return "accept_h0"
        if self.n >= self.max_n:
            return "accept_h0" if self.llr < 0 else "accept_h1"
        return "continue"

    @property
    def boundaries(self) -> tuple[float, float]:
        """(lower, upper) LLR boundaries — for plotting."""
        return (self._lower, self._upper)


def run_sequential_audit(
    outcomes: Iterable[bool],
    p0: float,
    p1: float,
    alpha: float = 0.05,
    beta: float = 0.10,
    max_n: int = 1000,
) -> dict:
    """Run SPRT over a stream of pass/fail outcomes, stopping as soon as a
    decision is reached (or outcomes run out / max_n is hit).

    Returns a dict with the decision, how many items it took, and the LLR
    trace + boundaries so the run can be plotted.
    """
    state = SPRTState(p0=p0, p1=p1, alpha=alpha, beta=beta, max_n=max_n)
    decision: Decision = "continue"
    for outcome in outcomes:
        decision = state.update(bool(outcome))
        if decision != "continue":
            break

    lower, upper = state.boundaries
    return {
        "decision": decision,
        "n_items": state.n,
        "n_pass": state.n_pass,
        "observed_pass_rate": round(state.n_pass / state.n, 4) if state.n else None,
        "llr_trace": state.trace,
        "lower_boundary": lower,
        "upper_boundary": upper,
        "p0": p0,
        "p1": p1,
    }
