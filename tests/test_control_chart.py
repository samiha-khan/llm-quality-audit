import pytest

from llm_audit.audit.control_chart import BatchResult, build_p_chart


def test_stable_process_has_no_flags():
    # Same pass rate every batch, decent size -> nothing should trip.
    batches = [BatchResult(label=f"batch-{i}", n=200, n_pass=190) for i in range(10)]
    points = build_p_chart(batches)
    assert all(not p.out_of_control for p in points)


def test_sudden_drop_trips_rule1():
    good = [BatchResult(label=f"good-{i}", n=200, n_pass=190) for i in range(6)]
    bad = BatchResult(label="incident", n=200, n_pass=100)  # pass rate collapses
    points = build_p_chart(good + [bad])
    incident_point = points[-1]
    assert incident_point.out_of_control
    assert "rule1_beyond_3sigma" in incident_point.flags


def test_sustained_small_drift_trips_rule2():
    # A drift too small to cross 3-sigma on any single point, but
    # persistently on the same side, should trip rule 2.
    good = [BatchResult(label=f"good-{i}", n=500, n_pass=475) for i in range(6)]  # p=0.95
    drifted = [BatchResult(label=f"drift-{i}", n=500, n_pass=450) for i in range(3)]  # p=0.90
    points = build_p_chart(good + drifted)
    flagged = [p for p in points if "rule2_two_of_three_beyond_2sigma" in p.flags]
    assert len(flagged) >= 1


def test_smaller_batches_get_wider_control_limits():
    batches = [
        BatchResult(label="small", n=20, n_pass=19),
        BatchResult(label="large", n=2000, n_pass=1900),
    ]
    points = build_p_chart(batches)
    small_pt = next(p for p in points if p.label == "small")
    large_pt = next(p for p in points if p.label == "large")
    small_width = small_pt.ucl - small_pt.lcl
    large_width = large_pt.ucl - large_pt.lcl
    assert small_width > large_width


def test_empty_batches_raises():
    with pytest.raises(ValueError):
        build_p_chart([])


def test_center_line_is_pooled_pass_rate():
    batches = [
        BatchResult(label="a", n=100, n_pass=90),
        BatchResult(label="b", n=100, n_pass=80),
    ]
    points = build_p_chart(batches)
    # pooled: (90+80)/200 = 0.85
    assert points[0].center_line == pytest.approx(0.85)
    assert points[1].center_line == pytest.approx(0.85)
