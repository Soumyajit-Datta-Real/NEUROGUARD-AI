"""Version 1 API router."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import eeg, models, system

api_router = APIRouter()
api_router.include_router(system.router, tags=["system"])
api_router.include_router(eeg.router, prefix="/eeg", tags=["eeg"])
api_router.include_router(models.router, prefix="/models", tags=["models"])

__all__ = ["api_router"]
