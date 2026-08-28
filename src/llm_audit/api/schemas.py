from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class ItemIn(BaseModel):
    id: str
    prompt: str
    response: str
    context: Optional[str] = None
    category: Optional[str] = None
    gold_label: Optional[dict[str, int]] = None


class AuditRequest(BaseModel):
    rubric_id: str
    items: list[ItemIn]
    sample_size: Optional[int] = None
    confidence_level: float = 0.95
    margin_of_error: float = 0.05
    pass_threshold: float = 0.7


class RubricOut(BaseModel):
    id: str
    name: str
    description: str
    task_type: str
    criteria: list[str]
