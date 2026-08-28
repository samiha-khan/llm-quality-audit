import pytest

from llm_audit.audit.agreement import cohens_kappa, kappa_interpretation, percent_agreement


def test_percent_agreement_perfect():
    assert percent_agreement([1, 2, 3], [1, 2, 3]) == 1.0


def test_percent_agreement_none():
    assert percent_agreement([1, 2, 3], [4, 5, 6]) == 0.0


def test_percent_agreement_mismatched_lengths_raises():
    with pytest.raises(ValueError):
        percent_agreement([1, 2], [1, 2, 3])


def test_cohens_kappa_perfect_agreement():
    labels = [1, 2, 3, 1, 2, 3, 1, 2]
    assert cohens_kappa(labels, labels) == pytest.approx(1.0)


def test_cohens_kappa_known_textbook_example():
    # Classic 2x2 example (Sim & Wright, 2005 style): two raters, binary
    # yes/no diagnosis over 100 subjects.
    # Confusion matrix:
    #            rater_b=yes  rater_b=no
    # rater_a=yes      45          15
    # rater_a=no        5          35
    rater_a = ["yes"] * 60 + ["no"] * 40
    rater_b = ["yes"] * 45 + ["no"] * 15 + ["yes"] * 5 + ["no"] * 35
    kappa = cohens_kappa(rater_a, rater_b)
    # observed agreement = (45+35)/100 = 0.80
    # expected agreement = 0.6*0.5 + 0.4*0.5 = 0.50
    # kappa = (0.80 - 0.50) / (1 - 0.50) = 0.60
    assert kappa == pytest.approx(0.60, abs=0.01)


def test_cohens_kappa_below_chance_can_be_negative():
    rater_a = ["yes", "no"] * 25
    rater_b = ["no", "yes"] * 25  # systematically opposite
    kappa = cohens_kappa(rater_a, rater_b)
    assert kappa < 0


def test_kappa_interpretation_bands():
    assert kappa_interpretation(-0.1) == "poor (worse than chance)"
    assert kappa_interpretation(0.1) == "slight"
    assert kappa_interpretation(0.35) == "fair"
    assert kappa_interpretation(0.55) == "moderate"
    assert kappa_interpretation(0.75) == "substantial"
    assert kappa_interpretation(0.95) == "almost perfect"
