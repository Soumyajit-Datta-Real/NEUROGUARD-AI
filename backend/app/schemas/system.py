"""Pydantic response models for system endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ComponentStatus(BaseModel):
    name: str
    status: Literal["available", "unavailable", "not_implemented"]
    detail: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app: str
    version: str
    environment: str
    database: ComponentStatus
    components: list[ComponentStatus] = Field(default_factory=list)


class SystemInfoResponse(BaseModel):
    app: str
    version: str
    environment: str
    python_version: str
    api_prefix: str
    max_upload_mb: int
    paths: dict[str, str]
    features: dict[str, bool]
