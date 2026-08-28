"""LLM-as-a-Judge backend using the real Anthropic Claude API.

Design notes (why it's built this way):
  * The client is dependency-injected. Production code passes no `client`
    and gets a real `anthropic.Anthropic()`; tests pass a fake client that
    returns fixture responses, so the test suite never makes a network
    call and never needs an API key. This is the same pattern used for
    any external-service integration in a CI-friendly codebase.
  * The judge asks for strict JSON and validates it against the rubric's
    criteria before returning a result, so a malformed model response
    fails loudly (`JudgeParseError`) instead of silently corrupting an
    audit run.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Optional, Protocol

from .base import Item, Judge, JudgeResult
from .rubric import Rubric

DEFAULT_MODEL = "claude-sonnet-4-5-20250929"

SYSTEM_PROMPT = """You are a meticulous quality auditor scoring model outputs \
against a fixed rubric. You are strict, consistent, and you justify every \
score with a specific reason grounded in the response text. You always \
respond with a single JSON object and nothing else — no markdown fences, \
no commentary before or after."""


class JudgeParseError(RuntimeError):
    """Raised when the judge's response can't be parsed into valid scores."""


class _AnthropicMessagesClient(Protocol):
    """The minimal surface of the Anthropic SDK this module depends on —
    narrow on purpose, so a fake test client only needs to implement one
    method."""

    def create(self, **kwargs: Any) -> Any: ...


def _build_prompt(item: Item, rubric: Rubric) -> str:
    parts = [
        rubric.to_prompt_block(),
        "",
        "You are scoring the RESPONSE below, given the ORIGINAL PROMPT",
    ]
    if item.context:
        parts.append("and the SOURCE CONTEXT it should be grounded in.")
    parts += [
        "",
        f"ORIGINAL PROMPT:\n{item.prompt}",
    ]
    if item.context:
        parts.append(f"\nSOURCE CONTEXT:\n{item.context}")
    parts += [
        f"\nRESPONSE TO SCORE:\n{item.response}",
        "",
        "Return a JSON object with exactly this shape:",
        "{",
        '  "scores": {' + ", ".join(f'"{c.name}": <int>' for c in rubric.criteria) + "},",
        '  "rationale": "<2-4 sentences citing specific evidence from the response>"',
        "}",
    ]
    return "\n".join(parts)


def _extract_json(text: str) -> dict:
    """Model output is occasionally wrapped in prose or a code fence
    despite instructions; pull the first top-level JSON object out."""
    text = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fence_match.group(1) if fence_match else text
    brace_match = re.search(r"\{.*\}", candidate, re.DOTALL)
    if not brace_match:
        raise JudgeParseError(f"No JSON object found in judge response: {text[:200]!r}")
    try:
        return json.loads(brace_match.group(0))
    except json.JSONDecodeError as e:
        raise JudgeParseError(f"Judge response was not valid JSON: {e}") from e


class AnthropicJudge(Judge):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        client: Optional[_AnthropicMessagesClient] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

        if client is not None:
            self._messages = client
            return

        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it, put it in a .env file "
                "(see .env.example), or pass api_key=... / client=... explicitly. "
                "For tests, inject a fake client instead of a real API key — "
                "see tests/test_judge_mocked.py."
            )
        import anthropic  # imported lazily so the module is importable without the SDK

        self._messages = anthropic.Anthropic(api_key=api_key).messages

    def score(self, item: Item, rubric: Rubric) -> JudgeResult:
        prompt = _build_prompt(item, rubric)
        response = self._messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        parsed = _extract_json(raw_text)

        scores = parsed.get("scores", {})
        expected = set(rubric.criterion_names())
        got = set(scores.keys())
        if got != expected:
            raise JudgeParseError(
                f"Judge returned criteria {sorted(got)}, expected {sorted(expected)}"
            )
        for name, val in scores.items():
            if not isinstance(val, int) or not (rubric.scale_min <= val <= rubric.scale_max):
                raise JudgeParseError(
                    f"Score for '{name}' is {val!r}, expected an int in "
                    f"[{rubric.scale_min}, {rubric.scale_max}]"
                )

        return JudgeResult(
            item_id=item.id,
            rubric_id=rubric.id,
            scores=scores,
            weighted_score=rubric.weighted_score(scores),
            rationale=parsed.get("rationale", ""),
            raw_response=raw_text,
            model=self.model,
        )
