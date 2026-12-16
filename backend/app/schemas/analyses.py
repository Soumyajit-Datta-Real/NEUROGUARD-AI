"""Request and response models for the analysis endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from app.schemas.eeg import AnnotationItem
from pydantic import BaseModel, Field


class AnalysisCreateRequest(BaseModel):
    recording_id: str = Field(min_length=1)
    model_name: str | None = Field(
        None, description="Registered model name. The active model is used when omitted."
    )
    acknowledge_experimental: bool = Field(
        False,
        description="Explicit acknowledgement required to run an experimental model.",
    )


class NemotronSummaryRequest(BaseModel):
    share_derived_results: bool = Field(
        False,
        description="Explicit consent to send structured EEG analysis results to NVIDIA Nemotron.",
    )


class NemotronSummaryResponse(BaseModel):
    summary: str
    model: str
    generated_at: datetime


class ChannelContribution(BaseModel):
    channel: str
    contribution: float
    share: float


class CandidateEventResponse(BaseModel):
    id: str
    start_time: float
    end_time: float
    predicted_class: str
    model_score: float
    uncertainty: float | None = None
    relevant_channels: list[ChannelContribution] | None = None


class AnalysisSummary(BaseModel):
    id: str
    recording_id: str
    recording_filename: str | None = None
    model_id: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    research_status: Literal["experimental", "validated", "unusable"] = "experimental"
    status: str
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    event_count: int = 0
    scoring: dict[str, Any] | None = None
    nemotron_summary: str | None = None
    nemotron_model: str | None = None
    nemotron_generated_at: datetime | None = None
    disclaimer: str = (
        "Research finding only. Not a medical diagnosis."
    )


class AnalysisDetail(AnalysisSummary):
    events: list[CandidateEventResponse] = Field(default_factory=list)


class AnalysisListResponse(BaseModel):
    analyses: list[AnalysisSummary]
    total: int


class WindowComparisonResponse(BaseModel):
    available: bool
    rule: str
    threshold: float | None = None
    window_overlap_fraction: float = 0.5
    total_windows: int = 0
    expert_positive_windows: int = 0
    predicted_positive_windows: int = 0
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    true_negative: int = 0
    sensitivity: float | None = None
    precision: float | None = None
    specificity: float | None = None
    f1: float | None = None
    accuracy: float | None = None
    note: str | None = None


class AnnotationComparisonResponse(BaseModel):
    analysis_id: str
    recording_id: str
    annotations_available: bool
    annotations: list[AnnotationItem]
    events: list[CandidateEventResponse]
    rule: str
    match_mode: Literal["any", "one_to_one"] = "any"
    min_overlap_seconds: float
    min_annotation_coverage: float = 0.0
    min_event_coverage: float = 0.0
    matches: list[dict[str, Any]]
    missed_annotations: list[AnnotationItem]
    extra_events: list[CandidateEventResponse]
    summary: dict[str, int]
    window_comparison: WindowComparisonResponse
    disclaimer: str = "Research finding only. Not a medical diagnosis."
