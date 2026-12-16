"""Response models for generated PDF reports."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class ReportSummary(BaseModel):
    id: str
    analysis_id: str
    recording_id: str
    recording_filename: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    created_at: datetime
    download_url: str
    size_bytes: int | None = None
    disclaimer: str = "Research finding only. Not a medical diagnosis."


class ReportListResponse(BaseModel):
    reports: list[ReportSummary] = Field(default_factory=list)
    total: int = 0
    disclaimer: str = "Research finding only. Not a medical diagnosis."
