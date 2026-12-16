"""Version 1 API router."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import analyses, eeg, models, reports, research, system

api_router = APIRouter()
api_router.include_router(system.router, tags=["system"])
api_router.include_router(eeg.router, prefix="/eeg", tags=["eeg"])
api_router.include_router(models.router, prefix="/models", tags=["models"])
api_router.include_router(analyses.router, prefix="/analyses", tags=["analyses"])
api_router.include_router(research.router, prefix="/research", tags=["research"])
api_router.include_router(reports.router, prefix="/reports", tags=["reports"])

__all__ = ["api_router"]
