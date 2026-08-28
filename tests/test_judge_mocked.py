"""Tests the AnthropicJudge's prompt construction and response parsing
without any network access or API key, by injecting a fake client that
implements the same narrow `.create(**kwargs)` surface the real SDK does.
"""
from __future__ import annotations

import pytest

from llm_audit.judge.anthropic_judge import AnthropicJudge, JudgeParseError
from llm_audit.judge.base import Item


class _FakeTextBlock:
    def __init__(self, text: str):
        self.type = "text"
        self.text = text


class _FakeMessage:
    def __init__(self, text: str):
        self.content = [_FakeTextBlock(text)]


class FakeMessagesClient:
    """Records every call it receives and returns a pre-scripted response."""

    def __init__(self, response_text: str):
        self.response_text = response_text
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeMessage(self.response_text)


@pytest.fixture
def item() -> Item:
    return Item(
        id="q1",
        prompt="How do I reverse a string in Python?",
        response="Use slicing: my_string[::-1].",
        category="coding",
    )


def test_prompt_includes_rubric_and_item_content(helpfulness_rubric, item, judge_response_fixtures):
    client = FakeMessagesClient(judge_response_fixtures["valid"])
    judge = AnthropicJudge(client=client)

    judge.score(item, helpfulness_rubric)

    sent_prompt = client.calls[0]["messages"][0]["content"]
    assert "relevance" in sent_prompt
    assert item.prompt in sent_prompt
    assert item.response in sent_prompt
    assert client.calls[0]["model"] == judge.model


def test_valid_response_produces_correct_weighted_score(helpfulness_rubric, item, judge_response_fixtures):
    client = FakeMessagesClient(judge_response_fixtures["valid"])
    judge = AnthropicJudge(client=client)

    result = judge.score(item, helpfulness_rubric)

    assert result.scores == {"relevance": 5, "completeness": 4, "clarity": 5, "actionability": 5}
    assert result.weighted_score == helpfulness_rubric.weighted_score(result.scores)
    assert result.rationale
    assert result.item_id == "q1"
    assert result.rubric_id == helpfulness_rubric.id


def test_json_wrapped_in_markdown_fence_is_still_parsed(helpfulness_rubric, item, judge_response_fixtures):
    client = FakeMessagesClient(judge_response_fixtures["valid_fenced"])
    judge = AnthropicJudge(client=client)

    result = judge.score(item, helpfulness_rubric)

    assert result.scores["relevance"] == 5


def test_missing_criterion_raises_judge_parse_error(helpfulness_rubric, item, judge_response_fixtures):
    client = FakeMessagesClient(judge_response_fixtures["missing_criterion"])
    judge = AnthropicJudge(client=client)

    with pytest.raises(JudgeParseError, match="expected"):
        judge.score(item, helpfulness_rubric)


def test_out_of_range_score_raises_judge_parse_error(helpfulness_rubric, item, judge_response_fixtures):
    client = FakeMessagesClient(judge_response_fixtures["out_of_range"])
    judge = AnthropicJudge(client=client)

    with pytest.raises(JudgeParseError, match="expected an int"):
        judge.score(item, helpfulness_rubric)


def test_non_json_response_raises_judge_parse_error(helpfulness_rubric, item, judge_response_fixtures):
    client = FakeMessagesClient(judge_response_fixtures["not_json"])
    judge = AnthropicJudge(client=client)

    with pytest.raises(JudgeParseError):
        judge.score(item, helpfulness_rubric)


def test_missing_api_key_and_no_client_raises_clear_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        AnthropicJudge()
