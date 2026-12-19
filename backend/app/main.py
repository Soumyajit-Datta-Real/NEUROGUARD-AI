"""FastAPI application entry point."""

from __future__ import annotations

import shutil
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.v1 import api_router
from app.core.config import BACKEND_ROOT, settings
from app.core.logging import configure_logging, get_logger
from app.db.session import init_db
from app.inference import laboratory
from app.jobs.queue import job_queue

log = get_logger(__name__)


def seed_models() -> None:
    """Copy the bundled checkpoints to the model folder when it is empty."""
    source = BACKEND_ROOT / "models"
    target = settings.resolve(settings.model_dir)
    if target == source or (target / "registry.json").is_file():
        return
    if (source / "registry.json").is_file():
        shutil.copytree(source, target, dirs_exist_ok=True)
        log.info("Seeded model folder %s from bundled checkpoints", target)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    settings.ensure_directories()
    if settings.is_production:
        seed_models()
    init_db()
    laboratory.recover_stale_jobs()
    job_queue.start()
    log.info(
        "%s %s starting in %s mode",
        settings.app_name,
        __version__,
        settings.environment,
    )
    yield
    job_queue.stop()
    log.info("%s stopped", settings.app_name)


def create_app() -> FastAPI:
    app = FastAPI(
        title=f"{settings.app_name} API",
        version=__version__,
        description=(
            "Research platform for EEG signal analysis and AI-assisted candidate "
            "event detection. Outputs are research findings, not medical diagnoses."
        ),
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router, prefix=settings.api_v1_prefix)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        log.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "detail": "An unexpected server error occurred.",
                "path": request.url.path,
            },
        )

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "name": settings.app_name,
            "version": __version__,
            "docs": "/api/docs",
            "health": f"{settings.api_v1_prefix}/health",
        }

    return app


app = create_app()
