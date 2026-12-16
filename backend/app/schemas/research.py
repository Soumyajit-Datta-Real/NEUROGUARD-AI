"""Response models for the research metrics endpoint."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class EvaluationSummary(BaseModel):
    id: str
    model_name: str
    model_version: str
    architecture: str = ""
    dataset: str = ""
    partition: str = "test"
    seed: int | None = None
    split_seed: int | None = None
    threshold: float
    processing_seconds: float
    created_at: datetime
    headline: dict[str, Any] = Field(default_factory=dict)


class EvaluationDetail(EvaluationSummary):
    confidence_intervals: dict[str, Any] | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class ModelComparisonRow(BaseModel):
    evaluation_id: str
    model_name: str
    model_version: str
    seed: int | None = None
    threshold: float
    processing_seconds: float
    created_at: datetime
    headline: dict[str, Any] = Field(default_factory=dict)


class ModelResearchSummary(BaseModel):
    model_name: str
    model_version: str
    dataset: str
    partition: str
    evaluation_count: int
    mean_event_sensitivity: float | None = None
    mean_event_f1: float | None = None
    mean_false_alarms_per_hour: float | None = None


class ResearchMetricsResponse(BaseModel):
    total: int
    latest_evaluation_id: str | None = None
    evaluations: list[EvaluationSummary] = Field(default_factory=list)
    selected: EvaluationDetail | None = None
    comparison: list[ModelComparisonRow] = Field(default_factory=list)
    model_summaries: list[ModelResearchSummary] = Field(default_factory=list)
    note: str | None = None
    disclaimer: str = "Research finding only. Not a medical diagnosis."
