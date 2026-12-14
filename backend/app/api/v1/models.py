"""Model registry endpoint.

The registry reads the local model folder and the ``models`` table. Until a
checkpoint is trained, the list is empty on purpose. No sample or placeholder
model is reported here.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter

from app.core.config import settings

router = APIRouter()


@router.get("", summary="List registered models")
def list_models() -> dict[str, object]:
    registry_path = settings.resolve(settings.model_dir) / "registry.json"
    if not registry_path.exists():
        return {
            "models": [],
            "active_model_id": None,
            "note": (
                "No model is registered. Train a model and write registry.json "
                "to make it available for inference."
            ),
        }

    try:
        payload = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"models": [], "active_model_id": None, "error": f"invalid registry: {exc}"}

    return {
        "models": payload.get("models", []),
        "active_model_id": payload.get("active_model_id"),
        "note": payload.get("note"),
    }
