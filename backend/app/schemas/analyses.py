"""Request and response models for the analysis endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class AnalysisCreateRequest(BaseModel):
    recording_id: str = Field(min_length=1)
    model_name: str | None = Field(
        None, description="Registered model name. The active model is used when omitted."
    )


class CandidateEventResponse(BaseModel):
    id: str
    start_time: float
    end_time: float
    predicted_class: str
    model_score: float
    uncertainty: float | None = None
    relevant_channels: str | None = None


class AnalysisSummary(BaseModel):
    id: str
    recording_id: str
    recording_filename: str | None = None
    model_id: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    status: str
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    event_count: int = 0
    scoring: dict[str, Any] | None = None
    disclaimer: str = (
        "Research finding only. Not a medical diagnosis."
    )


class AnalysisDetail(AnalysisSummary):
    events: list[CandidateEventResponse] = Field(default_factory=list)


class AnalysisListResponse(BaseModel):
    analyses: list[AnalysisSummary]
    total: int
