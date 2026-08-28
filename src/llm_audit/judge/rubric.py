"""Rubric definitions for LLM-as-a-Judge scoring.

A rubric is a versioned, weighted set of criteria used to score a single
item. Rubrics are authored as YAML so non-engineers (quality leads,
domain experts) can propose and review changes without touching code —
mirroring how auditing SOPs are typically owned in a quality org.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class RubricCriterion(BaseModel):
    name: str
    description: str
    weight: float = Field(gt=0, le=1)

    @field_validator("name")
    @classmethod
    def _slug_name(cls, v: str) -> str:
        return v.strip().lower().replace(" ", "_")


class Rubric(BaseModel):
    id: str
    name: str
    description: str = ""
    task_type: str = "general"
    scale_min: int = 1
    scale_max: int = 5
    criteria: List[RubricCriterion]

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> "Rubric":
        total = sum(c.weight for c in self.criteria)
        if not (0.98 <= total <= 1.02):
            raise ValueError(
                f"Rubric '{self.id}' criterion weights sum to {total:.3f}, expected ~1.0"
            )
        return self

    def criterion_names(self) -> List[str]:
        return [c.name for c in self.criteria]

    def weighted_score(self, scores: dict) -> float:
        """Combine per-criterion raw scores (on the rubric's scale) into a
        single weighted score, normalized to a 0-1 scale."""
        missing = set(self.criterion_names()) - set(scores.keys())
        if missing:
            raise ValueError(f"Missing scores for criteria: {sorted(missing)}")
        span = self.scale_max - self.scale_min
        total = 0.0
        for c in self.criteria:
            normalized = (scores[c.name] - self.scale_min) / span if span else 0.0
            total += normalized * c.weight
        return round(total, 4)

    def to_prompt_block(self) -> str:
        """Render the rubric as instructions to embed in a judge prompt."""
        lines = [
            f"Rubric: {self.name} ({self.id})",
            f"Scale: integers from {self.scale_min} (worst) to {self.scale_max} (best) per criterion.",
            "Criteria:",
        ]
        for c in self.criteria:
            lines.append(f"- {c.name} (weight {c.weight:.2f}): {c.description}")
        return "\n".join(lines)


def load_rubric(path: str | Path) -> Rubric:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Rubric.model_validate(raw)


def load_rubrics_dir(dir_path: str | Path) -> dict[str, Rubric]:
    """Load every .yaml rubric in a directory, keyed by rubric id."""
    dir_path = Path(dir_path)
    rubrics: dict[str, Rubric] = {}
    for f in sorted(dir_path.glob("*.yaml")):
        rubric = load_rubric(f)
        rubrics[rubric.id] = rubric
    return rubrics
