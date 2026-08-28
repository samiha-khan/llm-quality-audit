"""Judge interface. Any scoring backend (a real LLM API, a future
different provider, or a test double) implements this same contract so
the rest of the pipeline never depends on a specific vendor SDK."""
from __future__ import annotations

import abc
from typing import Any, Optional

from pydantic import BaseModel, Field

from .rubric import Rubric


class Item(BaseModel):
    """A single unit of work to be judged: a model response, optionally
    grounded in source context, optionally carrying a human/gold label
    for meta-audit comparison."""

    id: str
    prompt: str
    response: str
    context: Optional[str] = None
    category: Optional[str] = None  # used for stratified sampling
    gold_label: Optional[dict[str, int]] = None  # human-assigned scores, if available
    metadata: dict[str, Any] = Field(default_factory=dict)


class JudgeResult(BaseModel):
    item_id: str
    rubric_id: str
    scores: dict[str, int]
    weighted_score: float
    rationale: str
    raw_response: str = ""
    model: str = ""


class Judge(abc.ABC):
    """Abstract base for an LLM-as-a-Judge backend."""

    @abc.abstractmethod
    def score(self, item: Item, rubric: Rubric) -> JudgeResult:
        """Score a single item against a rubric. Must return a JudgeResult
        with one integer score per rubric criterion."""
        raise NotImplementedError

    def score_batch(self, items: list[Item], rubric: Rubric) -> list[JudgeResult]:
        """Default sequential implementation; a real backend can override
        this for batching/concurrency."""
        return [self.score(item, rubric) for item in items]
