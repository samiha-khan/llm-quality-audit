from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_audit.judge.base import Item
from llm_audit.judge.rubric import Rubric, load_rubric

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def helpfulness_rubric() -> Rubric:
    return load_rubric(REPO_ROOT / "rubrics" / "helpfulness.yaml")


@pytest.fixture
def judge_response_fixtures() -> dict:
    with (FIXTURES / "judge_responses.json").open() as f:
        return json.load(f)


@pytest.fixture
def sample_items() -> list[Item]:
    """A small, hand-labeled population for pipeline/agreement tests.
    Deliberately mixes items the judge should score high, low, and
    ambiguous, across two categories, to exercise stratified sampling."""
    return [
        Item(
            id="a1",
            prompt="How do I reverse a string in Python?",
            response="Use slicing: my_string[::-1].",
            category="coding",
            gold_label={"relevance": 5, "completeness": 4, "clarity": 5, "actionability": 5},
        ),
        Item(
            id="a2",
            prompt="What's the time complexity of binary search?",
            response="Binary search is a sorting algorithm with O(n log n) complexity.",
            category="coding",
            gold_label={"relevance": 2, "completeness": 1, "clarity": 3, "actionability": 1},
        ),
        Item(
            id="a3",
            prompt="Explain what a hash map is.",
            response="A hash map stores key-value pairs using a hash function for ~O(1) lookup.",
            category="coding",
            gold_label={"relevance": 5, "completeness": 5, "clarity": 5, "actionability": 4},
        ),
        Item(
            id="a4",
            prompt="What causes seasons on Earth?",
            response="Earth's axial tilt causes seasons, not distance from the sun.",
            category="science",
            gold_label={"relevance": 5, "completeness": 4, "clarity": 4, "actionability": 2},
        ),
        Item(
            id="a5",
            prompt="What causes seasons on Earth?",
            response="Seasons happen because Earth gets closer and farther from the sun.",
            category="science",
            gold_label={"relevance": 4, "completeness": 1, "clarity": 3, "actionability": 1},
        ),
        Item(
            id="a6",
            prompt="What is the capital of Australia?",
            response="Canberra is the capital of Australia.",
            category="geography",
            gold_label={"relevance": 5, "completeness": 4, "clarity": 5, "actionability": 1},
        ),
    ]
