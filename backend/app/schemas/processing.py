"""Request and response models for the signal-processing endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ProcessingConfigResponse(BaseModel):
    low_cut: float
    high_cut: float
    notch_freq: float | None
    normalisation: str


class SignalChannelData(BaseModel):
    name: str
    unit: str
    data: list[float]


class SignalChannelQuality(BaseModel):
    name: str
    std: float
    peak_to_peak: float
    flags: list[str] = Field(default_factory=list)


class SignalQualityResponse(BaseModel):
    thresholds: dict[str, float]
    flagged_channels: list[str] = Field(default_factory=list)
    channels: list[SignalChannelQuality]
    warnings: list[str] = Field(default_factory=list)


class SignalWindowResponse(BaseModel):
    recording_id: str
    start_seconds: float
    duration_seconds: float
    sampling_frequency: float
    displayed_sampling_frequency: float
    sample_count: int
    unit: str
    channels: list[SignalChannelData]
    config: ProcessingConfigResponse
    warnings: list[str] = Field(default_factory=list)
    quality: SignalQualityResponse | None = None


class WindowFeatures(BaseModel):
    index: int
    start_seconds: float
    end_seconds: float
    rms: float
    band_power: dict[str, float]
    relative_power: dict[str, float]
    total_power: float


class SegmentRequest(BaseModel):
    low_cut: float = Field(0.5, ge=0.0, le=200.0)
    high_cut: float = Field(40.0, gt=0.0, le=500.0)
    notch_freq: float | None = Field(None, gt=0.0, le=500.0)
    normalisation: Literal["none", "zscore", "robust"] = "none"
    window_seconds: float = Field(2.0, ge=0.25, le=600.0)
    overlap: float = Field(0.0, ge=0.0, le=0.9)
    channels: list[str] | None = None


class SegmentResponse(BaseModel):
    recording_id: str
    sampling_frequency: float
    window_seconds: float
    overlap: float
    step_seconds: float
    window_count: int
    returned_windows: int
    channels: list[str]
    bands: dict[str, list[float]]
    config: ProcessingConfigResponse
    windows: list[WindowFeatures]
    warnings: list[str] = Field(default_factory=list)
