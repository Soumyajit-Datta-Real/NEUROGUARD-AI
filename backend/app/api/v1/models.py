"""Model registry endpoints.

The registry file lists the local checkpoints that can be used for inference.
A checkpoint is added only after its files and shapes are validated. There are
no sample or placeholder models here.
"""

from __future__ import annotations

from fastapi import APIRouter, Header, HTTPException, status

from app.api.deps import DbSession
from app.core.logging import get_logger
from app.inference import laboratory, registry
from app.schemas.models import (
    ModelEntryResponse,
    ModelLabResponse,
    ModelRegisterRequest,
    ModelRegistryResponse,
    ModelUnregisterResponse,
    ResearchStatusUpdateRequest,
    TrainingJob,
    TrainingRequest,
)

router = APIRouter()
log = get_logger(__name__)


def _registry_error(exc: registry.RegistryError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=exc.reason)


@router.get("", response_model=ModelRegistryResponse, summary="List registered models")
def list_models() -> ModelRegistryResponse:
    try:
        payload = registry.load_registry()
    except registry.RegistryError as exc:
        raise _registry_error(exc) from exc
    models = payload.get("models", [])
    note = (
        registry.REGISTRY_NOTE
        if models
        else (
            "No model is registered. Train a model and register its checkpoint "
            "to make it available for inference."
        )
    )
    return ModelRegistryResponse(
        models=models,
        active_model_id=payload.get("active_model_id"),
        note=note,
    )


@router.post(
    "/register",
    response_model=ModelEntryResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a trained checkpoint from the model directory",
)
def register_model(payload: ModelRegisterRequest, db: DbSession) -> ModelEntryResponse:
    try:
        entry = registry.register_model(
            db,
            model_name=payload.model_name,
            version=payload.version,
            model_dir=payload.model_dir,
            training_dataset=payload.training_dataset,
            activate=payload.activate,
        )
    except registry.RegistryError as exc:
        raise _registry_error(exc) from exc
    log.info(
        "Registered model %s v%s from %s",
        entry["model_name"],
        entry["version"],
        entry["checkpoint_location"],
    )
    return ModelEntryResponse(**entry)


@router.get(
    "/lab",
    response_model=ModelLabResponse,
    summary="Model Laboratory catalog: checkpoints, splits and evaluation history",
)
def model_lab(
    db: DbSession,
    admin_token: str | None = Header(
        None, alias=laboratory.ADMIN_TOKEN_HEADER
    ),
) -> ModelLabResponse:
    try:
        payload = laboratory.build_lab(db, admin_token)
    except registry.RegistryError as exc:
        raise _registry_error(exc) from exc
    return ModelLabResponse(**payload)


@router.post(
    "/lab/training",
    response_model=TrainingJob,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start a training run (admin role only)",
)
def start_training(
    payload: TrainingRequest,
    db: DbSession,
    admin_token: str | None = Header(
        None, alias=laboratory.ADMIN_TOKEN_HEADER
    ),
) -> TrainingJob:
    if not laboratory.training_role(admin_token)["authorized"]:
        raise HTTPException(
            status_code=403,
            detail=laboratory.role_error(admin_token),
        )
    try:
        job = laboratory.start_training(
            db,
            recipe=payload.recipe,
            run_name=payload.run_name,
            seeds=payload.seeds,
            epochs=payload.epochs,
        )
    except registry.RegistryError as exc:
        raise _registry_error(exc) from exc
    log.info("Started training job %s (%s)", job["id"], payload.recipe)
    return TrainingJob(**job)


@router.get(
    "/{model_name}",
    response_model=ModelEntryResponse,
    summary="One registered model",
)
def get_model(model_name: str) -> ModelEntryResponse:
    try:
        entry = registry.get_entry(model_name)
    except registry.RegistryError as exc:
        raise _registry_error(exc) from exc
    if entry is None:
        raise HTTPException(
            status_code=404, detail=f"Model '{model_name}' is not registered."
        )
    return ModelEntryResponse(**entry)


@router.post(
    "/{model_name}/activate",
    response_model=ModelEntryResponse,
    summary="Make a registered model the active model",
)
def activate_model(model_name: str, db: DbSession) -> ModelEntryResponse:
    try:
        entry = registry.set_active(db, model_name)
    except registry.RegistryError as exc:
        raise _registry_error(exc) from exc
    log.info("Activated model %s", model_name)
    return ModelEntryResponse(**entry)


@router.patch(
    "/{model_name}/research-status",
    response_model=ModelEntryResponse,
    summary="Set a model's research-use status (admin role only)",
)
def set_research_status(
    model_name: str,
    payload: ResearchStatusUpdateRequest,
    db: DbSession,
    admin_token: str | None = Header(
        None, alias=laboratory.ADMIN_TOKEN_HEADER
    ),
) -> ModelEntryResponse:
    if not laboratory.training_role(admin_token)["authorized"]:
        raise HTTPException(
            status_code=403,
            detail=laboratory.role_error(admin_token),
        )
    try:
        entry = registry.update_research_status(
            db,
            model_name,
            research_status=payload.research_status,
            rationale=payload.rationale,
        )
    except registry.RegistryError as exc:
        raise _registry_error(exc) from exc
    log.info("Set model %s research status to %s", model_name, payload.research_status)
    return ModelEntryResponse(**entry)


@router.delete(
    "/{model_name}",
    response_model=ModelUnregisterResponse,
    summary="Remove a model from the registry (checkpoint files stay on disk)",
)
def unregister_model(model_name: str, db: DbSession) -> ModelUnregisterResponse:
    try:
        result = registry.unregister_model(db, model_name)
    except registry.RegistryError as exc:
        raise _registry_error(exc) from exc
    log.info("Unregistered model %s", model_name)
    return ModelUnregisterResponse(**result)
