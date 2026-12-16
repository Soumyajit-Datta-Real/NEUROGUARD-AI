"""Request and response models for the EEG endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

ProcessingStatus = Literal["ready", "failed"]


class ChannelResponse(BaseModel):
    name: str
    kind: str
    unit: str | None = None
    sampling_frequency: float | None = None


class RecordingSummary(BaseModel):
    id: str
    original_filename: str
    file_format: str
    sampling_frequency: float | None
    channel_count: int | None
    duration_seconds: float | None
    dataset_source: str
    subject_ref: str | None
    processing_status: str
    uploaded_at: datetime


class RecordingDetail(RecordingSummary):
    size_bytes: int | None = None
    checksum_sha256: str | None = None
    recorded_at: datetime | None = None
    channel_warnings: list[str] = Field(default_factory=list)
    storage_location: str


class ChannelsResponse(BaseModel):
    recording_id: str
    channel_count: int
    channels: list[ChannelResponse]


class RecordingListResponse(BaseModel):
    recordings: list[RecordingSummary]
    total: int


class DeleteResponse(BaseModel):
    deleted: bool
    recording_id: str


class AnnotationItem(BaseModel):
    id: str | None = None
    onset: float
    duration: float
    end: float
    description: str
    source: str = "edf"


class AnnotationsResponse(BaseModel):
    recording_id: str
    file_format: str
    annotation_count: int
    annotations: list[AnnotationItem]
    note: str
