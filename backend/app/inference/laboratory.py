"""Model Laboratory: real checkpoints, splits, training settings and evaluation history.

The catalog is read from files under the model directory and from the stored
research evaluation rows. Nothing is invented: a checkpoint appears only when
``model.pt`` exists on disk, and each value comes from its stored JSON files.
Training controls need the admin role, proven by the configured admin token.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logging import get_logger
from app.db.models import AuditLog, ResearchEvaluation
from app.db.session import session_scope
from app.inference import registry
from app.ml import seed_study, seizure

log = get_logger(__name__)

RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
MAX_JOBS = 20
MAX_EVALUATIONS = 100
ADMIN_TOKEN_HEADER = "X-Admin-Token"
TRAINING_RECIPES: tuple[dict[str, str], ...] = (
    {
        "id": "seizure-chbmit",
        "model": "seizure",
        "dataset": "chbmit",
        "label": "CHB-MIT seizure model (logistic regression on band powers)",
    },
    {
        "id": "baseline-eegmat",
        "model": "baseline",
        "dataset": "eegmat",
        "label": "EEGMAT baseline (logistic regression on band powers)",
    },
    {
        "id": "eegnet-eegmat",
        "model": "eegnet",
        "dataset": "eegmat",
        "label": "EEGMAT EEGNet (raw epochs)",
    },
    {
        "id": "baseline-eegmmidb",
        "model": "baseline",
        "dataset": "eegmmidb",
        "label": "EEGMMIDB baseline (logistic regression on band powers)",
    },
    {
        "id": "eegnet-eegmmidb",
        "model": "eegnet",
        "dataset": "eegmmidb",
        "label": "EEGMMIDB EEGNet (raw epochs)",
    },
)
_RECIPES_BY_ID = {item["id"]: item for item in TRAINING_RECIPES}
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _parse_json_text(text: str | None) -> dict[str, Any]:
    if not text:
        return {}
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _features_dir(dataset: str) -> Path:
    return settings.resolve(settings.data_dir) / "features" / dataset


def _features_ready(model: str, dataset: str) -> bool:
    folder = _features_dir(dataset)
    if not folder.is_dir():
        return False
    if model == "seizure":
        return any(
            child.is_dir() and (child / "features.npz").is_file()
            for child in folder.iterdir()
        )
    if not (folder / "features.npz").is_file():
        return False
    if model == "eegnet" and not (folder / "raw_epochs.npz").is_file():
        return False
    return True


def training_role(admin_token: str | None) -> dict[str, Any]:
    expected = (settings.admin_token or "").strip()
    provided = (admin_token or "").strip()
    authorized = bool(
        expected
        and provided
        and secrets.compare_digest(
            provided.encode("utf-8"), expected.encode("utf-8")
        )
    )
    return {
        "required_role": "admin",
        "header": ADMIN_TOKEN_HEADER,
        "configured": bool(expected),
        "authorized": authorized,
    }


def role_error(admin_token: str | None) -> str:
    if not training_role(admin_token)["configured"]:
        return (
            "Training controls are disabled until NEUROGUARD_ADMIN_TOKEN is set "
            "on the backend."
        )
    return (
        "Training controls need the admin role. Send the admin token in the "
        f"{ADMIN_TOKEN_HEADER} header."
    )


def _architecture(description: str, entry: dict[str, Any] | None) -> str:
    if entry is not None:
        architecture = str(entry.get("architecture") or "").strip()
        if architecture:
            return architecture
    text = description.lower()
    if "eegnet" in text:
        return "eegnet"
    if "logistic regression" in text:
        return "logistic_regression_bandpower"
    slug = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return slug or "unknown"


def _compact_metrics(section: Any) -> dict[str, Any] | None:
    """Keep scalar metrics and flat numeric dicts, drop large nested lists."""
    if not isinstance(section, dict):
        return None
    compact: dict[str, Any] = {}
    for key, value in section.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            compact[key] = value
        elif isinstance(value, dict) and all(
            isinstance(item, (int, float)) for item in value.values()
        ):
            compact[key] = value
    return compact


def _checkpoints(
    root: Path, registry_models: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_location = {
        str(entry.get("checkpoint_location")): entry
        for entry in registry_models
        if entry.get("checkpoint_location")
    }
    result: list[dict[str, Any]] = []
    for model_pt in sorted(root.rglob("model.pt")):
        folder = model_pt.parent
        try:
            rel_folder = folder.relative_to(root).as_posix()
        except ValueError:
            continue
        rel_pt = f"{rel_folder}/model.pt"
        entry = by_location.get(rel_pt)
        metrics = _read_json(folder / "metrics.json")
        split_file = _read_json(folder / "split.json")
        split_value = split_file or metrics.get("split")
        split = split_value if isinstance(split_value, dict) else None
        config = metrics.get("config")
        training_config = config if isinstance(config, dict) else {}
        description = str(metrics.get("model") or "")
        labels = [str(item) for item in metrics.get("labels") or []]
        channels = metrics.get("channels")
        channel_list = [str(item) for item in channels] if isinstance(channels, list) else []
        input_shape = metrics.get("input_shape") or metrics.get("feature_shape")
        threshold = metrics.get("threshold")
        if not isinstance(threshold, (int, float)):
            threshold = None
        files = [
            {"name": path.name, "size_bytes": path.stat().st_size}
            for path in sorted(folder.iterdir())
            if path.is_file()
        ]
        split_seed = training_config.get("split_seed")
        if split_seed is None and isinstance(split, dict):
            split_seed = split.get("seed")
        result.append(
            {
                "path": rel_folder,
                "checkpoint_location": rel_pt,
                "architecture": _architecture(description, entry),
                "description": description,
                "dataset": str(metrics.get("dataset") or "") or None,
                "labels": labels,
                "channel_count": len(channel_list) or None,
                "input_shape": list(input_shape) if isinstance(input_shape, list) else None,
                "threshold": float(threshold) if threshold is not None else None,
                "seed": training_config.get("seed"),
                "split_seed": split_seed,
                "best_epoch": metrics.get("best_epoch"),
                "epochs_run": metrics.get("epochs_run"),
                "generated_at": metrics.get("generated_at"),
                "modified_at": datetime.fromtimestamp(
                    model_pt.stat().st_mtime, timezone.utc
                ),
                "size_bytes": sum(item["size_bytes"] for item in files),
                "files": files,
                "training_config": training_config,
                "split": split,
                "validation_metrics": _compact_metrics(metrics.get("validation")),
                "test_metrics": _compact_metrics(metrics.get("test")),
                "registered_model_name": entry.get("model_name") if entry else None,
                "registered_version": entry.get("version") if entry else None,
                "research_status": (
                    entry.get("research_status", "experimental") if entry else "experimental"
                ),
                "is_active": bool(entry.get("is_active")) if entry else False,
                "inference_compatible": (
                    labels == list(seizure.LABELS)
                    and threshold is not None
                    and bool(channel_list)
                ),
            }
        )
    return result


def _architectures(
    checkpoints: list[dict[str, Any]], registry_models: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {}

    def entry_for(name: str) -> dict[str, Any]:
        return table.setdefault(
            name,
            {
                "architecture": name,
                "description": "",
                "checkpoint_count": 0,
                "datasets": set(),
                "registered_models": set(),
            },
        )

    for checkpoint in checkpoints:
        item = entry_for(str(checkpoint["architecture"]))
        item["checkpoint_count"] += 1
        if checkpoint["description"] and not item["description"]:
            item["description"] = str(checkpoint["description"])
        if checkpoint["dataset"]:
            item["datasets"].add(str(checkpoint["dataset"]))
        if checkpoint["registered_model_name"]:
            item["registered_models"].add(str(checkpoint["registered_model_name"]))
    for entry in registry_models:
        architecture = str(entry.get("architecture") or "unknown")
        item = entry_for(architecture)
        item["registered_models"].add(str(entry.get("model_name") or ""))
        if entry.get("training_dataset"):
            item["datasets"].add(str(entry["training_dataset"]))
    return [
        {
            "architecture": name,
            "description": item["description"] or name,
            "checkpoint_count": item["checkpoint_count"],
            "datasets": sorted(item["datasets"]),
            "registered_models": sorted(item["registered_models"] - {""}),
        }
        for name, item in sorted(table.items())
    ]


def _evaluations(db: Session) -> list[dict[str, Any]]:
    rows = db.scalars(
        select(ResearchEvaluation)
        .order_by(ResearchEvaluation.created_at.desc(), ResearchEvaluation.id.desc())
        .limit(MAX_EVALUATIONS)
    ).all()
    result: list[dict[str, Any]] = []
    for row in rows:
        payload = _parse_json_text(row.metrics)
        headline = payload.get("headline")
        result.append(
            {
                "id": row.id,
                "model_name": row.model_name,
                "model_version": row.model_version,
                "architecture": row.architecture,
                "dataset": row.dataset,
                "partition": row.partition,
                "seed": row.seed,
                "split_seed": row.split_seed,
                "threshold": row.threshold,
                "processing_seconds": row.processing_seconds,
                "created_at": row.created_at,
                "headline": headline if isinstance(headline, dict) else {},
            }
        )
    return result


def training_recipes() -> list[dict[str, Any]]:
    return [
        {
            **item,
            "available": _features_ready(item["model"], item["dataset"]),
        }
        for item in TRAINING_RECIPES
    ]


def _job_response(job: dict[str, Any]) -> dict[str, Any]:
    return {**job, "seeds": list(job["seeds"])}


def list_jobs() -> list[dict[str, Any]]:
    with _JOBS_LOCK:
        jobs = [_job_response(job) for job in _JOBS.values()]
    jobs.sort(key=lambda item: item["started_at"], reverse=True)
    return jobs[:MAX_JOBS]


def build_lab(db: Session, admin_token: str | None) -> dict[str, Any]:
    registry_payload = registry.load_registry()
    registry_models = list(registry_payload.get("models") or [])
    root = registry.model_root().resolve()
    root.mkdir(parents=True, exist_ok=True)
    checkpoints = _checkpoints(root, registry_models)
    return {
        "architectures": _architectures(checkpoints, registry_models),
        "registered_models": registry_models,
        "active_model_id": registry_payload.get("active_model_id"),
        "checkpoints": checkpoints,
        "evaluations": _evaluations(db),
        "training": training_role(admin_token),
        "training_recipes": training_recipes(),
        "training_jobs": list_jobs(),
        "note": (
            "Checkpoints are scanned from the local model directory. Splits, "
            "configurations and training metrics come from each checkpoint's "
            "stored JSON files. Stored evaluation rows come from the research "
            "evaluation script."
        ),
    }


def _execute_training(
    recipe: dict[str, str], output_dir: Path, seeds: list[int], epochs: int | None
) -> None:
    features_dir = _features_dir(recipe["dataset"])
    if recipe["model"] == "seizure":
        config = (
            seizure.SeizureModelConfig(epochs=epochs)
            if epochs is not None
            else seizure.SeizureModelConfig()
        )
        seizure.run_seed_study(
            features_dir, output_dir, seeds=seeds, config=config, progress=None
        )
    else:
        seed_study.run_seed_study(
            features_dir,
            output_dir,
            model=recipe["model"],
            seeds=seeds,
            epochs=epochs,
            progress=None,
        )


def _run_job(
    job_id: str,
    recipe: dict[str, str],
    output_dir: Path,
    seeds: list[int],
    epochs: int | None,
) -> None:
    error: str | None = None
    try:
        _execute_training(recipe, output_dir, seeds, epochs)
    except Exception as exc:  # noqa: BLE001 - report the real failure
        error = str(exc) or type(exc).__name__
        log.exception("Training job %s failed", job_id)
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is not None:
            job["status"] = "failed" if error else "completed"
            job["finished_at"] = datetime.now(timezone.utc)
            job["error"] = error
    try:
        with session_scope() as db:
            db.add(
                AuditLog(
                    action="model.train_failed" if error else "model.train_complete",
                    resource_id=job_id,
                    detail=(
                        f"{recipe['id']} failed: {error}"
                        if error
                        else f"{recipe['id']} completed"
                    ),
                )
            )
    except Exception:  # pragma: no cover - audit must not hide job state
        log.exception("Could not write the training audit log for %s", job_id)


def start_training(
    db: Session,
    *,
    recipe: str,
    run_name: str,
    seeds: list[int],
    epochs: int | None,
) -> dict[str, Any]:
    recipe_def = _RECIPES_BY_ID.get(recipe)
    if recipe_def is None:
        raise registry.RegistryError("Unknown training recipe.", 422)
    name = str(run_name).strip()
    if not RUN_NAME_RE.fullmatch(name):
        raise registry.RegistryError(
            "run_name must use letters, digits, dot, dash or underscore "
            "(1-80 characters).",
            422,
        )
    clean_seeds: list[int] = []
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 10_000_000:
            raise registry.RegistryError(
                "Seeds must be whole numbers between 0 and 10000000.", 422
            )
        if seed in clean_seeds:
            raise registry.RegistryError("Seeds must be different.", 422)
        clean_seeds.append(seed)
    if not clean_seeds:
        raise registry.RegistryError("Give at least one seed.", 422)
    if epochs is not None and not 1 <= epochs <= 1000:
        raise registry.RegistryError("epochs must be between 1 and 1000.", 422)
    if not _features_ready(recipe_def["model"], recipe_def["dataset"]):
        raise registry.RegistryError(
            f"Feature files are not ready for {recipe_def['dataset']}. Run the "
            "dataset export first.",
            422,
        )

    output_dir = registry.model_root() / "runs" / name
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise registry.RegistryError(
            f"Run folder already exists: runs/{name}. Choose another run name.",
            409,
        ) from exc
    except OSError as exc:
        raise registry.RegistryError(
            f"The run folder could not be created: {exc}", 500
        ) from exc

    job_id = str(uuid.uuid4())
    job: dict[str, Any] = {
        "id": job_id,
        "recipe": recipe,
        "run_name": name,
        "output_folder": f"runs/{name}",
        "seeds": clean_seeds,
        "epochs": epochs,
        "status": "running",
        "started_at": datetime.now(timezone.utc),
        "finished_at": None,
        "error": None,
    }
    with _JOBS_LOCK:
        while len(_JOBS) >= MAX_JOBS:
            oldest = min(_JOBS, key=lambda key: _JOBS[key]["started_at"])
            del _JOBS[oldest]
        _JOBS[job_id] = job

    db.add(
        AuditLog(
            action="model.train_start",
            resource_id=job_id,
            detail=f"{recipe} run {name} seeds {clean_seeds}",
        )
    )
    db.commit()

    threading.Thread(
        target=_run_job,
        args=(job_id, recipe_def, output_dir, clean_seeds, epochs),
        daemon=True,
        name=f"train-{job_id[:8]}",
    ).start()
    return _job_response(job)
