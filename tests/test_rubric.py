from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_audit.judge.rubric import Rubric, load_rubric, load_rubrics_dir

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_all_shipped_rubrics_are_valid():
    rubrics = load_rubrics_dir(REPO_ROOT / "rubrics")
    assert len(rubrics) == 4
    for rubric in rubrics.values():
        # the model validator already enforced weights ~1.0 on load;
        # this just double-checks nothing regresses silently
        assert abs(sum(c.weight for c in rubric.criteria) - 1.0) < 0.02


def test_helpfulness_rubric_criteria(helpfulness_rubric):
    assert helpfulness_rubric.id == "helpfulness_v1"
    assert set(helpfulness_rubric.criterion_names()) == {
        "relevance",
        "completeness",
        "clarity",
        "actionability",
    }


def test_weighted_score_all_max_is_one(helpfulness_rubric):
    scores = {name: helpfulness_rubric.scale_max for name in helpfulness_rubric.criterion_names()}
    assert helpfulness_rubric.weighted_score(scores) == 1.0


def test_weighted_score_all_min_is_zero(helpfulness_rubric):
    scores = {name: helpfulness_rubric.scale_min for name in helpfulness_rubric.criterion_names()}
    assert helpfulness_rubric.weighted_score(scores) == 0.0


def test_weighted_score_missing_criterion_raises(helpfulness_rubric):
    scores = {"relevance": 5, "completeness": 5, "clarity": 5}  # missing actionability
    with pytest.raises(ValueError):
        helpfulness_rubric.weighted_score(scores)


def test_rubric_rejects_weights_not_summing_to_one():
    with pytest.raises(ValidationError):
        Rubric(
            id="bad_v1",
            name="Bad rubric",
            criteria=[
                {"name": "a", "description": "d", "weight": 0.5},
                {"name": "b", "description": "d", "weight": 0.2},
            ],
        )
