import pytest

from llm_audit.sampling.sampler import cochran_sample_size, random_sample, stratified_sample


def test_cochran_matches_known_reference_value():
    # Classic textbook case: infinite/large population, 95% confidence,
    # 5% margin, p=0.5 -> n0 = 1.96^2 * 0.25 / 0.05^2 = 384.16 -> 385
    n = cochran_sample_size(population_size=1_000_000, confidence_level=0.95, margin_of_error=0.05)
    assert n == 385


def test_cochran_finite_population_correction_reduces_sample_size():
    small_pop = cochran_sample_size(population_size=500, confidence_level=0.95, margin_of_error=0.05)
    large_pop = cochran_sample_size(population_size=1_000_000, confidence_level=0.95, margin_of_error=0.05)
    assert small_pop < large_pop
    assert small_pop <= 500


def test_cochran_sample_size_never_exceeds_population():
    n = cochran_sample_size(population_size=10, confidence_level=0.99, margin_of_error=0.01)
    assert n == 10


def test_cochran_rejects_unsupported_confidence_level():
    with pytest.raises(ValueError):
        cochran_sample_size(population_size=100, confidence_level=0.93)


def test_cochran_tighter_margin_requires_more_samples():
    loose = cochran_sample_size(population_size=100_000, margin_of_error=0.10)
    tight = cochran_sample_size(population_size=100_000, margin_of_error=0.02)
    assert tight > loose


def test_random_sample_size_and_reproducibility():
    items = list(range(100))
    s1 = random_sample(items, 10, seed=1)
    s2 = random_sample(items, 10, seed=1)
    s3 = random_sample(items, 10, seed=2)
    assert len(s1) == 10
    assert s1 == s2  # same seed -> same sample
    assert s1 != s3  # different seed -> (almost certainly) different sample


def test_random_sample_caps_at_population_size():
    items = list(range(5))
    assert len(random_sample(items, 100)) == 5


def test_stratified_sample_covers_every_nonempty_stratum():
    items = [{"cat": "a"}] * 90 + [{"cat": "b"}] * 10
    sample = stratified_sample(items, strata_key=lambda x: x["cat"], sample_size=20)
    cats = {i["cat"] for i in sample}
    assert cats == {"a", "b"}, "minority stratum 'b' should not be dropped entirely"


def test_stratified_sample_is_proportionally_allocated():
    items = [{"cat": "a"}] * 80 + [{"cat": "b"}] * 20
    sample = stratified_sample(items, strata_key=lambda x: x["cat"], sample_size=50)
    a_count = sum(1 for i in sample if i["cat"] == "a")
    b_count = sum(1 for i in sample if i["cat"] == "b")
    assert a_count == 40
    assert b_count == 10


def test_stratified_sample_reproducible_with_seed():
    items = [{"cat": "a", "i": i} for i in range(50)]
    s1 = stratified_sample(items, strata_key=lambda x: x["cat"], sample_size=10, seed=7)
    s2 = stratified_sample(items, strata_key=lambda x: x["cat"], sample_size=10, seed=7)
    assert s1 == s2


def test_stratified_sample_returns_all_items_if_sample_size_exceeds_population():
    items = [{"cat": "a"}] * 5
    sample = stratified_sample(items, strata_key=lambda x: x["cat"], sample_size=100)
    assert len(sample) == 5
