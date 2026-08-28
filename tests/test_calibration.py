import pytest

from llm_audit.audit.calibration import track_calibration


def _perfect_batch(label, ids):
    labels = {i: (i % 5) for i in ids}
    return (label, dict(labels), dict(labels))


def _noisy_batch(label, ids, flip_fraction):
    gold = {i: (i % 5) for i in ids}
    auditor = dict(gold)
    n_flip = int(len(ids) * flip_fraction)
    for i in ids[:n_flip]:
        auditor[i] = (gold[i] + 1) % 5
    return (label, auditor, gold)


def test_consistently_good_auditor_never_flagged():
    ids = list(range(20))
    batches = [_perfect_batch(f"b{i}", ids) for i in range(5)]
    points = track_calibration(batches)
    assert all(not p.needs_coaching for p in points)
    assert all(p.kappa == pytest.approx(1.0) for p in points)


def test_consecutive_bad_batches_trigger_coaching():
    ids = list(range(30))
    batches = [
        _perfect_batch("b1", ids),
        _noisy_batch("b2", ids, flip_fraction=0.8),
        _noisy_batch("b3", ids, flip_fraction=0.8),
    ]
    points = track_calibration(batches, threshold=0.40, min_consecutive_low=2)
    assert points[0].needs_coaching is False
    assert points[1].needs_coaching is False  # first low batch — not yet a streak
    assert points[2].needs_coaching is True
    assert "consecutive" in points[2].reason


def test_single_bad_batch_does_not_trigger_coaching():
    ids = list(range(30))
    batches = [
        _perfect_batch("b1", ids),
        _noisy_batch("b2", ids, flip_fraction=0.8),
        _perfect_batch("b3", ids),
    ]
    points = track_calibration(batches, threshold=0.40, min_consecutive_low=2)
    assert all(not p.needs_coaching for p in points)


def test_raises_when_no_shared_items():
    with pytest.raises(ValueError):
        track_calibration([("b1", {"a": 1}, {"b": 1})])


def test_n_items_reflects_shared_ids_only():
    auditor = {"a": 1, "b": 2, "extra": 3}
    gold = {"a": 1, "b": 2, "other": 4}
    points = track_calibration([("b1", auditor, gold)])
    assert points[0].n_items == 2
