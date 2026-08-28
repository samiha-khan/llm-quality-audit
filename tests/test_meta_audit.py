import pytest

from llm_audit.audit.meta_audit import coaching_flags, evaluate_auditor_performance


def test_evaluate_auditor_performance_perfect_match():
    labels = {"i1": 5, "i2": 3, "i3": 1}
    result = evaluate_auditor_performance(labels, labels)
    assert result["percent_agreement"] == 1.0
    assert result["disagreements"] == []
    assert result["disagreement_rate"] == 0.0


def test_evaluate_auditor_performance_flags_disagreements():
    auditor = {"i1": 5, "i2": 3, "i3": 1, "i4": 4}
    gold = {"i1": 5, "i2": 1, "i3": 1, "i4": 2}
    result = evaluate_auditor_performance(auditor, gold)
    disagreement_ids = {d["item_id"] for d in result["disagreements"]}
    assert disagreement_ids == {"i2", "i4"}
    assert result["disagreement_rate"] == pytest.approx(0.5)


def test_evaluate_auditor_performance_only_uses_shared_ids():
    auditor = {"i1": 5, "i2": 3, "extra_auditor_only": 9}
    gold = {"i1": 5, "i2": 3, "extra_gold_only": 1}
    result = evaluate_auditor_performance(auditor, gold)
    assert result["n_items"] == 2
    assert result["percent_agreement"] == 1.0


def test_evaluate_auditor_performance_raises_on_no_overlap():
    with pytest.raises(ValueError):
        evaluate_auditor_performance({"i1": 1}, {"i2": 1})


def test_coaching_flags_ranks_by_largest_gap():
    auditor = {"i1": 5, "i2": 3, "i3": 1}
    gold = {"i1": 4, "i2": 3, "i3": 5}  # i1 off by 1, i2 off by 0, i3 off by 4
    result = evaluate_auditor_performance(auditor, gold)
    flags = coaching_flags(result, top_n=2)
    assert [f["item_id"] for f in flags] == ["i3", "i1"]


def test_coaching_flags_respects_top_n():
    auditor = {f"i{i}": i for i in range(10)}
    gold = {f"i{i}": 0 for i in range(10)}
    result = evaluate_auditor_performance(auditor, gold)
    assert len(coaching_flags(result, top_n=3)) == 3
