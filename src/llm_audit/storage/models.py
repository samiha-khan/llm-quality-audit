"""Persistence models. SQLite by default (zero setup for a portfolio demo
or CI run); point DATABASE_URL at Postgres for anything long-lived — the
schema doesn't change."""
from __future__ import annotations

import datetime as dt
from typing import Any, Optional

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class ItemRecord(Base):
    __tablename__ = "items"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    prompt: Mapped[str] = mapped_column(Text)
    response: Mapped[str] = mapped_column(Text)
    context: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    category: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    gold_label: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    item_metadata: Mapped[dict] = mapped_column(JSON, default=dict)

    judge_results: Mapped[list["JudgeResultRecord"]] = relationship(back_populates="item")


class JudgeResultRecord(Base):
    __tablename__ = "judge_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    item_id: Mapped[str] = mapped_column(ForeignKey("items.id"))
    audit_run_id: Mapped[int] = mapped_column(ForeignKey("audit_runs.id"))
    rubric_id: Mapped[str] = mapped_column(String)
    scores: Mapped[dict] = mapped_column(JSON)
    weighted_score: Mapped[float] = mapped_column(Float)
    rationale: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(String, default="")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    item: Mapped["ItemRecord"] = relationship(back_populates="judge_results")
    audit_run: Mapped["AuditRunRecord"] = relationship(back_populates="judge_results")


class AuditRunRecord(Base):
    __tablename__ = "audit_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    rubric_id: Mapped[str] = mapped_column(String)
    population_size: Mapped[int] = mapped_column(Integer)
    sample_size: Mapped[int] = mapped_column(Integer)
    confidence_level: Mapped[float] = mapped_column(Float)
    margin_of_error: Mapped[float] = mapped_column(Float)
    summary: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    judge_results: Mapped[list["JudgeResultRecord"]] = relationship(back_populates="audit_run")
