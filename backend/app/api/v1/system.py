"""System health and build information.

The health endpoint reports what the process can actually do. It never
reports a component as available unless the import succeeds.
"""

from __future__ import annotations

import importlib
import platform
import sys
from functools import lru_cache

from fastapi import APIRouter

from app import __version__
from app.core.config import settings
from app.db.session import database_health
from app.schemas.system import ComponentStatus, HealthResponse, SystemInfoResponse

router = APIRouter()

# Components the platform needs, in the order later modules use them.
_REQUIRED = [
    ("numpy", "signal processing"),
    ("scipy", "filters"),
    ("pandas", "feature tables"),
    ("mne", "EDF/EDF+ loading"),
    ("torch", "deep learning"),
    ("reportlab", "PDF reports"),
]


@lru_cache(maxsize=1)
def _component_report() -> tuple[ComponentStatus, ...]:
    """Import each component once and report the real result.

    Importing is the only honest check: a package can be installed while a
    compiled module is blocked by an operating system policy.
    """
    report: list[ComponentStatus] = []
    for name, purpose in _REQUIRED:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - report any import failure
            message = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            report.append(
                ComponentStatus(
                    name=name,
                    status="unavailable",
                    detail=f"{purpose}: {message}",
                )
            )
        else:
            report.append(ComponentStatus(name=name, status="available", detail=purpose))
    return tuple(report)


@router.get("/health", response_model=HealthResponse, summary="Service health")
def health() -> HealthResponse:
    db = database_health()
    components = list(_component_report())
    db_component = ComponentStatus(
        name="database",
        status="available" if db["status"] == "ok" else "unavailable",
        detail=db["dialect"] if db["status"] == "ok" else db.get("detail"),
    )
    all_ok = db_component.status == "available" and all(
        c.status == "available" for c in components
    )
    return HealthResponse(
        status="ok" if all_ok else "degraded",
        app=settings.app_name,
        version=__version__,
        environment=settings.environment,
        database=db_component,
        components=components,
    )


@router.get("/system/info", response_model=SystemInfoResponse, summary="Build information")
def system_info() -> SystemInfoResponse:
    return SystemInfoResponse(
        app=settings.app_name,
        version=__version__,
        environment=settings.environment,
        python_version=platform.python_version(),
        api_prefix=settings.api_v1_prefix,
        max_upload_mb=settings.max_upload_mb,
        paths={
            "data": str(settings.resolve(settings.data_dir)),
            "uploads": str(settings.resolve(settings.upload_dir)),
            "models": str(settings.resolve(settings.model_dir)),
            "reports": str(settings.resolve(settings.report_dir)),
        },
        features={
            "eeg_upload": True,
            "eeg_workstation": True,
            "ai_inference": True,
            "nemotron_explanations": bool((settings.nvidia_api_key or "").strip()),
            "explainability": True,
            "signal_quality": True,
            "annotation_comparison": True,
            "research_analytics": True,
            "report_generation": True,
            "model_laboratory": True,
            "auth": False,
        },
    )


@router.get("/system/runtime", summary="Runtime details")
def runtime() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "executable": sys.executable,
    }
