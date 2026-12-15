"""Request and response models for the model registry endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ModelRegisterRequest(BaseModel):
    model_name: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
        description="Unique model name, for example seizure-chbmit-v1",
    )
    version: str = Field(min_length=1, max_length=32)
    model_dir: str = Field(
        min_length=1,
        max_length=512,
        description="Checkpoint folder inside the model directory, for example seizure-chbmit/seed-42",
    )
    training_dataset: str | None = Field(None, max_length=128)
    activate: bool = False


class ModelEntryResponse(BaseModel):
    model_name: str
    architecture: str
    version: str
    checkpoint_location: str
    training_dataset: str | None = None
    labels: list[str]
    channels: list[str]
    threshold: float
    event_config: dict[str, Any]
    feature_spec: dict[str, Any]
    evaluation_metadata: dict[str, Any] | None = None
    created_at: str
    is_active: bool = False


class ModelRegistryResponse(BaseModel):
    models: list[ModelEntryResponse]
    active_model_id: str | None = None
    note: str | None = None
