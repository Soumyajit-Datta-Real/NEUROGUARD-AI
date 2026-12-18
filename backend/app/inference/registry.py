"""File-backed model registry for seizure checkpoints.

The registry file is ``models/registry.json``. It lists the checkpoints that
can be used for inference and which one is active. The ``models`` table keeps
a matching row so an analysis can point to a model version.

Only checkpoints with the CHB-MIT band-power layout are accepted: 17 (or more)
named EEG channels, 5 bands, labels ``background`` and ``seizure``, a scaler
and a probability threshold.
"""

from __future__ import annotations

import json
import math
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import AuditLog, Model
from app.ml import seizure
from app.ml.chbmit_export import SeizureExportConfig
from app.ml.features import BAND_ORDER

MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ARCHITECTURE = "logistic_regression_bandpower"
REGISTRY_NOTE = (
    "Registered local checkpoints. Outputs are research findings, not "
    "medical diagnoses."
)
_LOCK = threading.Lock()


class RegistryError(Exception):
    """Registry problem with an HTTP status code for the API layer."""

    def __init__(self, reason: str, status_code: int = 422) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status_code = status_code


def model_root() -> Path:
    root = settings.resolve(settings.model_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root


def registry_path() -> Path:
    return model_root() / "registry.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty() -> dict[str, Any]:
    return {"active_model_id": None, "updated_at": None, "models": []}


def load_registry() -> dict[str, Any]:
    path = registry_path()
    if not path.is_file():
        return _empty()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistryError(f"The model registry file is not readable: {exc}", 500) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("models", []), list):
        raise RegistryError("The model registry file has an invalid format.", 500)
    payload.setdefault("models", [])
    payload.setdefault("active_model_id", None)
    return payload


def _write(payload: dict[str, Any]) -> None:
    path = registry_path()
    payload["updated_at"] = _now()
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def get_entry(model_name: str) -> dict[str, Any] | None:
    for entry in load_registry()["models"]:
        if entry.get("model_name") == model_name:
            return entry
    return None


def active_entry() -> dict[str, Any] | None:
    payload = load_registry()
    active = payload.get("active_model_id")
    if not active:
        return None
    for entry in payload["models"]:
        if entry.get("model_name") == active:
            return entry
    return None


def _feature_spec(checkpoint: dict[str, Any] | None = None) -> dict[str, Any]:
    """Feature pipeline settings saved with a checkpoint.

    Checkpoints saved before the feature upgrade carry no ``feature_config``.
    They keep the original 2 s band powers, no per-recording normalisation and
    no artifact rejection.
    """
    defaults = SeizureExportConfig()
    feature_config = (checkpoint or {}).get("feature_config") or {}
    window_seconds = float(
        feature_config.get("window_seconds", defaults.window_seconds)
    )
    legacy = not feature_config
    spec: dict[str, Any] = {
        "bands": list(feature_config.get("bands") or BAND_ORDER),
        "window_seconds": window_seconds,
        "stride_seconds": float(
            feature_config.get("stride_seconds", defaults.stride_seconds)
        ),
        "sampling_rate": float(feature_config.get("sampling_rate", 256.0)),
        "low_cut": float(feature_config.get("low_cut", defaults.low_cut)),
        "high_cut": float(feature_config.get("high_cut", defaults.high_cut)),
        "notch_freq": feature_config.get("notch_freq", defaults.notch_freq),
        "context_seconds": float(
            feature_config.get("context_seconds", window_seconds)
        ),
        "normalisation": str(feature_config.get("normalisation", "none")),
        "artifact_flat_std_uv": (
            0.0
            if legacy
            else float(
                feature_config.get(
                    "artifact_flat_std_uv", defaults.artifact_flat_std_uv
                )
            )
        ),
        "artifact_ptp_limit_uv": (
            None
            if legacy
            else float(
                feature_config.get(
                    "artifact_ptp_limit_uv", defaults.artifact_ptp_limit_uv
                )
            )
        ),
    }
    return spec


def _event_config(config: dict[str, Any]) -> dict[str, Any]:
    try:
        smooth = int(config["smooth_windows"])
        minimum = float(config["min_event_seconds"])
        gap = float(config["merge_gap_seconds"])
        seizure.EventConfig(smooth, minimum, gap)
    except (KeyError, TypeError, ValueError) as exc:
        raise RegistryError(f"Checkpoint has a bad event configuration: {exc}") from exc
    return {
        "smooth_windows": smooth,
        "min_event_seconds": minimum,
        "merge_gap_seconds": gap,
    }


def _evaluation_metadata(metrics: dict[str, Any], checkpoint: dict[str, Any]) -> dict[str, Any]:
    config = checkpoint.get("config") or {}
    evaluation: dict[str, Any] = {
        "seed": config.get("seed"),
        "split_seed": config.get("split_seed"),
    }
    test = metrics.get("test")
    keep = (
        "patients",
        "records",
        "hours",
        "seizures",
        "detected",
        "sensitivity",
        "false_alarms",
        "false_alarms_per_hour",
        "window_accuracy",
        "window_balanced_accuracy",
        "detection_delay_seconds",
    )
    if isinstance(test, dict):
        evaluation["partition"] = "test"
        evaluation["test"] = {key: test.get(key) for key in keep if key in test}
    if isinstance(metrics.get("note"), str):
        evaluation["note"] = metrics["note"]
    calibration = checkpoint.get("calibration") or metrics.get("calibration")
    if isinstance(calibration, dict):
        evaluation["calibration"] = calibration
    return evaluation


def register_model(
    db: Session,
    *,
    model_name: str,
    version: str,
    model_dir: str,
    training_dataset: str | None = None,
    activate: bool = False,
) -> dict[str, Any]:
    """Validate a trained checkpoint folder and add it to the registry."""
    name = str(model_name).strip()
    if not MODEL_NAME_RE.fullmatch(name):
        raise RegistryError(
            "model_name must use letters, digits, dot, dash or underscore "
            "(1-128 characters)."
        )
    clean_version = str(version).strip()
    if not clean_version or len(clean_version) > 32:
        raise RegistryError("version must be 1-32 characters.")

    root = model_root().resolve()
    try:
        folder = (root / str(model_dir).strip()).resolve()
        folder.relative_to(root)
    except (ValueError, OSError):
        raise RegistryError("model_dir must be a folder inside the model directory.") from None
    if not folder.is_dir():
        raise RegistryError(f"Model folder not found: {model_dir}")

    checkpoint_path = folder / "model.pt"
    if not checkpoint_path.is_file():
        raise RegistryError(f"No model.pt in {model_dir}.")
    try:
        model, checkpoint = seizure.load_checkpoint(checkpoint_path)
    except Exception as exc:
        raise RegistryError(f"Checkpoint could not be loaded: {exc}") from exc

    labels = [str(value) for value in checkpoint.get("labels", [])]
    channels = [str(value) for value in checkpoint.get("channels", [])]
    input_shape = list(checkpoint.get("input_shape", []))
    if labels != list(seizure.LABELS):
        raise RegistryError("Checkpoint labels must be ['background', 'seizure'].")
    feature_config = checkpoint.get("feature_config") or {}
    window_seconds = float(feature_config.get("window_seconds", 2.0))
    context_seconds = float(feature_config.get("context_seconds", window_seconds))
    scales = 2 if context_seconds > window_seconds + 1e-9 else 1
    per_channel = len(BAND_ORDER) * scales
    if not channels or input_shape != [len(channels), per_channel]:
        raise RegistryError("Checkpoint feature shape does not match channel x band features.")
    if len({name.strip().upper() for name in channels}) != len(channels):
        raise RegistryError("Checkpoint channel names must be unique.")
    expected = len(channels) * per_channel
    mean = np.asarray(checkpoint.get("feature_mean", []))
    std = np.asarray(checkpoint.get("feature_std", []))
    if mean.shape != (expected,) or std.shape != (expected,):
        raise RegistryError("Checkpoint scaler does not match the feature shape.")
    model_type = seizure.checkpoint_model_type(checkpoint)
    if model_type == "xgboost":
        model_features = int(getattr(model, "num_features", 0))
    else:
        model_features = int(getattr(model, "in_features", 0))
    if model_features != expected:
        raise RegistryError("Checkpoint weights do not match the feature shape.")
    try:
        threshold = float(checkpoint["threshold"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RegistryError("Checkpoint has no threshold.") from exc
    if not 0.0 < threshold < 1.0:
        raise RegistryError("Checkpoint threshold must be between 0 and 1.")

    config = checkpoint.get("config") or {}
    metrics: dict[str, Any] = {}
    metrics_file = folder / "metrics.json"
    if metrics_file.is_file():
        try:
            loaded = json.loads(metrics_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RegistryError(f"metrics.json is not readable: {exc}") from exc
        if isinstance(loaded, dict):
            metrics = loaded

    dataset = (str(training_dataset or "").strip() or str(metrics.get("dataset") or "").strip() or "chbmit")[:128]
    architecture = seizure.checkpoint_architecture(checkpoint)
    entry: dict[str, Any] = {
        "model_name": name,
        "architecture": architecture,
        "version": clean_version,
        "checkpoint_location": checkpoint_path.relative_to(root).as_posix(),
        "training_dataset": dataset,
        "labels": labels,
        "channels": channels,
        "threshold": threshold,
        "event_config": _event_config(config),
        "feature_spec": _feature_spec(checkpoint),
        "evaluation_metadata": _evaluation_metadata(metrics, checkpoint),
        "research_status": "experimental",
        "research_status_rationale": (
            "Newly registered checkpoints require independent research review."
        ),
        "created_at": _now(),
        "is_active": False,
    }

    with _LOCK:
        payload = load_registry()
        existing = next(
            (item for item in payload["models"] if item.get("model_name") == name),
            None,
        )
        keep_active = bool(activate or (existing and existing.get("is_active")))
        if keep_active:
            for item in payload["models"]:
                item["is_active"] = False
            entry["is_active"] = True
        if existing is not None:
            entry["created_at"] = existing.get("created_at") or entry["created_at"]
            payload["models"] = [
                entry if item.get("model_name") == name else item
                for item in payload["models"]
            ]
        else:
            payload["models"].append(entry)
        active_names = [
            item["model_name"] for item in payload["models"] if item.get("is_active")
        ]
        payload["active_model_id"] = active_names[0] if active_names else None
        _write(payload)

    row = model_row_for(db, entry)
    db.add(
        AuditLog(
            action="model.register",
            resource_id=row.id,
            detail=f"{name} v{clean_version} from {entry['checkpoint_location']}",
        )
    )
    db.commit()
    return entry


def model_row_for(db: Session, entry: dict[str, Any]) -> Model:
    """Find or create the ``models`` row that matches a registry entry."""
    active = 1 if entry.get("is_active") else 0
    row = db.scalar(select(Model).where(Model.model_name == entry["model_name"]))
    if row is None:
        row = Model(model_name=entry["model_name"])
        db.add(row)
    row.architecture = str(entry.get("architecture") or ARCHITECTURE)
    row.version = str(entry.get("version") or "")
    row.checkpoint_location = str(entry.get("checkpoint_location") or "")
    row.training_dataset = entry.get("training_dataset")
    row.evaluation_metadata = json.dumps(entry.get("evaluation_metadata") or {})
    row.is_active = active
    db.flush()
    if active:
        others = db.scalars(
            select(Model).where(Model.id != row.id, Model.is_active == 1)
        ).all()
        for other in others:
            other.is_active = 0
    return row


def set_active(db: Session, model_name: str) -> dict[str, Any]:
    """Make one registered model the active model."""
    with _LOCK:
        payload = load_registry()
        target = next(
            (item for item in payload["models"] if item.get("model_name") == model_name),
            None,
        )
        if target is None:
            raise RegistryError(f"Model '{model_name}' is not registered.", 404)
        if target.get("research_status", "experimental") == "unusable":
            raise RegistryError(
                "An unusable model cannot be activated. Review or replace its "
                "checkpoint first.",
                409,
            )
        for item in payload["models"]:
            item["is_active"] = item.get("model_name") == model_name
        payload["active_model_id"] = model_name
        _write(payload)
        entry = dict(target)
        entry["is_active"] = True

    row = model_row_for(db, entry)
    db.add(AuditLog(action="model.activate", resource_id=row.id, detail=model_name))
    db.commit()
    return entry


def update_research_status(
    db: Session,
    model_name: str,
    *,
    research_status: str,
    rationale: str,
) -> dict[str, Any]:
    """Set a research-use status with rationale and held-out evidence checks."""
    with _LOCK:
        payload = load_registry()
        target = next(
            (item for item in payload["models"] if item.get("model_name") == model_name),
            None,
        )
        if target is None:
            raise RegistryError(f"Model '{model_name}' is not registered.", 404)
        if research_status == "validated":
            test = (target.get("evaluation_metadata") or {}).get("test")
            required = (
                "patients",
                "records",
                "hours",
                "sensitivity",
                "false_alarms_per_hour",
            )
            if not isinstance(test, dict) or any(
                test.get(key) is None for key in required
            ):
                raise RegistryError(
                    "Research validation requires held-out test patients, records, "
                    "hours, sensitivity, and false-alarms-per-hour evidence."
                )
            if any(isinstance(test[key], bool) for key in required):
                raise RegistryError("The held-out evaluation evidence must be numeric.")
            try:
                patients, records, hours, sensitivity, false_alarms = (
                    float(test[key]) for key in required
                )
            except (TypeError, ValueError):
                raise RegistryError(
                    "The held-out evaluation evidence must be numeric."
                ) from None
            if not all(
                math.isfinite(value)
                for value in (patients, records, hours, sensitivity, false_alarms)
            ) or (
                patients <= 0
                or records <= 0
                or hours <= 0
                or not 0 <= sensitivity <= 1
                or false_alarms < 0
            ):
                raise RegistryError("The held-out evaluation evidence is invalid.")
        target["research_status"] = research_status
        target["research_status_rationale"] = rationale.strip()
        target["research_status_updated_at"] = _now()
        if (
            research_status == "unusable"
            and payload.get("active_model_id") == model_name
        ):
            payload["active_model_id"] = None
            target["is_active"] = False
        _write(payload)
        entry = dict(target)

    row = model_row_for(db, entry)
    if research_status == "unusable":
        row.is_active = 0
    db.add(
        AuditLog(
            action="model.research_status",
            resource_id=row.id,
            detail=f"{research_status}: {rationale.strip()}",
        )
    )
    db.commit()
    return entry


def unregister_model(db: Session, model_name: str) -> dict[str, Any]:
    """Remove a model from the registry. Checkpoint files stay on disk."""
    with _LOCK:
        payload = load_registry()
        target = next(
            (item for item in payload["models"] if item.get("model_name") == model_name),
            None,
        )
        if target is None:
            raise RegistryError(f"Model '{model_name}' is not registered.", 404)
        was_active = payload.get("active_model_id") == model_name or bool(
            target.get("is_active")
        )
        payload["models"] = [
            item for item in payload["models"] if item.get("model_name") != model_name
        ]
        if was_active:
            payload["active_model_id"] = None
        _write(payload)

    row = db.scalar(select(Model).where(Model.model_name == model_name))
    if row is not None:
        row.is_active = 0
    db.add(
        AuditLog(
            action="model.unregister",
            resource_id=row.id if row is not None else model_name,
            detail=model_name,
        )
    )
    db.commit()
    return {"model_name": model_name, "unregistered": True, "was_active": was_active}
