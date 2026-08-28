import pytest

from llm_audit.sampling.sequential import SPRTState, run_sequential_audit


def test_all_passes_accepts_h0_quickly():
    # 100% observed pass rate is overwhelming evidence for the "good"
    # hypothesis (p0=0.95) over the "bad" one (p1=0.80) — should stop
    # well short of a fixed 385-item sample.
    outcomes = [True] * 200
    result = run_sequential_audit(outcomes, p0=0.95, p1=0.80)
    assert result["decision"] == "accept_h0"
    assert result["n_items"] < 50


def test_all_fails_accepts_h1_quickly():
    outcomes = [False] * 200
    result = run_sequential_audit(outcomes, p0=0.95, p1=0.80)
    assert result["decision"] == "accept_h1"
    assert result["n_items"] < 50


def test_outcomes_exhausted_before_decision_stops_at_end():
    outcomes = [True, False] * 3  # ambiguous, short stream
    result = run_sequential_audit(outcomes, p0=0.95, p1=0.80)
    assert result["n_items"] == 6
    assert result["decision"] in {"continue", "accept_h0", "accept_h1"}


def test_max_n_forces_a_decision():
    # p0 and p1 barely differ, so each observation moves the log-likelihood
    # ratio by a tiny amount — nowhere near enough to cross either boundary
    # within max_n. The cap must still force a stop rather than "continue"
    # forever.
    outcomes = [True, False] * 1000
    result = run_sequential_audit(outcomes, p0=0.5001, p1=0.4999, max_n=50)
    assert result["n_items"] == 50
    assert result["decision"] in {"accept_h0", "accept_h1"}


def test_sequential_uses_fewer_items_than_fixed_sample_for_clear_cases():
    from llm_audit.sampling.sampler import cochran_sample_size

    fixed_n = cochran_sample_size(population_size=100_000, confidence_level=0.95, margin_of_error=0.05)
    outcomes = [True] * 500
    result = run_sequential_audit(outcomes, p0=0.95, p1=0.80)
    assert result["n_items"] < fixed_n


def test_rejects_invalid_hypothesis_ordering():
    with pytest.raises(ValueError):
        SPRTState(p0=0.5, p1=0.8)  # p1 must be < p0


def test_rejects_invalid_alpha_beta():
    with pytest.raises(ValueError):
        SPRTState(p0=0.9, p1=0.5, alpha=1.5)


def test_llr_trace_length_matches_items_seen():
    state = SPRTState(p0=0.95, p1=0.80, max_n=10)
    for outcome in [True, True, False]:
        state.update(outcome)
    assert len(state.trace) == 3
    assert state.n == 3
    assert state.n_pass == 2


def test_boundaries_are_ordered_lower_below_upper():
    state = SPRTState(p0=0.95, p1=0.80)
    lower, upper = state.boundaries
    assert lower < upper
