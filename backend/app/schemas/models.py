"""Request and response models for the model registry endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from app.schemas.research import EvaluationSummary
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


class ResearchStatusUpdateRequest(BaseModel):
    research_status: Literal["experimental", "validated", "unusable"]
    rationale: str = Field(min_length=10, max_length=512)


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
    research_status: Literal["experimental", "validated", "unusable"] = "experimental"
    research_status_rationale: str | None = None
    created_at: str
    is_active: bool = False


class ModelRegistryResponse(BaseModel):
    models: list[ModelEntryResponse]
    active_model_id: str | None = None
    note: str | None = None


class ModelUnregisterResponse(BaseModel):
    model_name: str
    unregistered: bool = True
    was_active: bool = False


class CheckpointFile(BaseModel):
    name: str
    size_bytes: int


class CheckpointSummary(BaseModel):
    path: str
    checkpoint_location: str
    architecture: str
    description: str = ""
    dataset: str | None = None
    labels: list[str] = Field(default_factory=list)
    channel_count: int | None = None
    input_shape: list[int] | None = None
    threshold: float | None = None
    seed: int | None = None
    split_seed: int | None = None
    best_epoch: int | None = None
    epochs_run: int | None = None
    generated_at: str | None = None
    modified_at: datetime
    size_bytes: int
    files: list[CheckpointFile] = Field(default_factory=list)
    training_config: dict[str, Any] = Field(default_factory=dict)
    split: dict[str, Any] | None = None
    validation_metrics: dict[str, Any] | None = None
    test_metrics: dict[str, Any] | None = None
    registered_model_name: str | None = None
    registered_version: str | None = None
    research_status: Literal["experimental", "validated", "unusable"] = "experimental"
    is_active: bool = False
    inference_compatible: bool = False


class ArchitectureSummary(BaseModel):
    architecture: str
    description: str = ""
    checkpoint_count: int = 0
    datasets: list[str] = Field(default_factory=list)
    registered_models: list[str] = Field(default_factory=list)


class TrainingRoleStatus(BaseModel):
    required_role: str
    header: str
    configured: bool
    authorized: bool


class TrainingRecipe(BaseModel):
    id: str
    model: str
    dataset: str
    label: str
    available: bool


class TrainingJob(BaseModel):
    id: str
    recipe: str
    run_name: str
    output_folder: str
    seeds: list[int]
    epochs: int | None = None
    status: str
    seeds_done: int = 0
    current_seed: int | None = None
    message: str | None = None
    started_at: datetime
    finished_at: datetime | None = None
    error: str | None = None


class ModelComparisonMetric(BaseModel):
    mean: float
    std: float
    min: float
    max: float
    n: int


class ModelComparisonGroup(BaseModel):
    architecture: str
    dataset: str | None = None
    checkpoint_count: int
    seeds: list[int] = Field(default_factory=list)
    checkpoints: list[str] = Field(default_factory=list)
    metrics: dict[str, ModelComparisonMetric] = Field(default_factory=dict)


class TrainingRequest(BaseModel):
    recipe: str = Field(min_length=1, max_length=64)
    run_name: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$",
    )
    seeds: list[int] = Field(default_factory=lambda: [42], min_length=1, max_length=10)
    epochs: int | None = Field(None, ge=1, le=1000)


class ModelLabResponse(BaseModel):
    architectures: list[ArchitectureSummary] = Field(default_factory=list)
    registered_models: list[ModelEntryResponse] = Field(default_factory=list)
    active_model_id: str | None = None
    checkpoints: list[CheckpointSummary] = Field(default_factory=list)
    comparisons: list[ModelComparisonGroup] = Field(default_factory=list)
    evaluations: list[EvaluationSummary] = Field(default_factory=list)
    training: TrainingRoleStatus
    training_recipes: list[TrainingRecipe] = Field(default_factory=list)
    training_jobs: list[TrainingJob] = Field(default_factory=list)
    note: str
    disclaimer: str = "Research finding only. Not a medical diagnosis."
