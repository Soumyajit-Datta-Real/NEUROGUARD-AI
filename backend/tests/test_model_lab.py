"""Tests for the Model Laboratory catalog, checkpoint actions and training role."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.inference import laboratory
from tests.test_inference import MODEL_CHANNELS, MODELS_API, _register, _write_checkpoint

LAB_API = f"{MODELS_API}/lab"
DISCLAIMER = "Research finding only. Not a medical diagnosis."


@pytest.fixture()
def lab_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Each test gets its own model folder, admin token and empty job list."""
    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setattr(settings, "model_dir", root)
    monkeypatch.setattr(settings, "admin_token", None)
    with laboratory._JOBS_LOCK:
        laboratory._JOBS.clear()
    yield root
    with laboratory._JOBS_LOCK:
        laboratory._JOBS.clear()


def _write_lab_checkpoint(root: Path, relative: str = "seizure-chbmit/seed-42") -> Path:
    folder = root / relative
    _write_checkpoint(folder, threshold=0.05, bias=(0.0, 1.0))
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    metrics.update(
        {
            "model": "logistic regression on window band powers",
            "labels": ["background", "seizure"],
            "channels": list(MODEL_CHANNELS),
            "threshold": 0.05,
            "generated_at": "2026-01-02T03:04:05+00:00",
            "config": {
                "epochs": 200,
                "seed": 42,
                "split_seed": 42,
                "smooth_windows": 3,
                "min_event_seconds": 4.0,
                "merge_gap_seconds": 1.0,
            },
            "validation": {
                "patients": 2,
                "sensitivity": 0.9,
                "curve": {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]},
            },
            "test": {
                "patients": 3,
                "hours": 7.92,
                "false_alarms_per_hour": 77.41,
                "detection_delay_seconds": {"median": -1.0},
            },
        }
    )
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (folder / "split.json").write_text(
        json.dumps(
            {
                "seed": 42,
                "cases": {
                    "train": ["chb01"],
                    "validation": ["chb03"],
                    "test": ["chb02", "chb17"],
                },
            }
        ),
        encoding="utf-8",
    )
    return folder


def _wait_job(client: TestClient, job_id: str, token: str = "") -> dict:
    for _ in range(100):
        response = client.get(
            LAB_API, headers={"X-Admin-Token": token} if token else None
        )
        assert response.status_code == 200, response.text
        for job in response.json()["training_jobs"]:
            if job["id"] == job_id and job["status"] != "running":
                return job
        time.sleep(0.05)
    raise AssertionError("Training job did not finish in time.")


def test_empty_lab_catalog(client: TestClient, lab_env: Path) -> None:
    response = client.get(LAB_API)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["checkpoints"] == []
    assert body["architectures"] == []
    assert body["registered_models"] == []
    assert body["active_model_id"] is None
    assert body["evaluations"] == []
    assert body["training"] == {
        "required_role": "admin",
        "header": "X-Admin-Token",
        "configured": False,
        "authorized": False,
    }
    assert body["disclaimer"] == DISCLAIMER
    assert body["training_recipes"]
    assert all(recipe["available"] is False for recipe in body["training_recipes"])


def test_lab_reads_real_checkpoint_files(
    client: TestClient, lab_env: Path
) -> None:
    _write_lab_checkpoint(lab_env)
    response = client.get(LAB_API)
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["checkpoints"]) == 1
    checkpoint = body["checkpoints"][0]
    assert checkpoint["path"] == "seizure-chbmit/seed-42"
    assert checkpoint["checkpoint_location"] == "seizure-chbmit/seed-42/model.pt"
    assert checkpoint["architecture"] == "logistic_regression_bandpower"
    assert checkpoint["dataset"] == "chbmit"
    assert checkpoint["threshold"] == 0.05
    assert checkpoint["seed"] == 42
    assert checkpoint["split_seed"] == 42
    assert checkpoint["training_config"]["epochs"] == 200
    assert checkpoint["split"]["cases"]["test"] == ["chb02", "chb17"]
    assert checkpoint["validation_metrics"]["sensitivity"] == 0.9
    # Nested curve lists are dropped from the compact metric view.
    assert "curve" not in checkpoint["validation_metrics"]
    assert checkpoint["test_metrics"]["false_alarms_per_hour"] == 77.41
    assert checkpoint["inference_compatible"] is True
    assert checkpoint["registered_model_name"] is None
    assert {item["name"] for item in checkpoint["files"]} >= {
        "model.pt",
        "metrics.json",
        "split.json",
    }
    assert checkpoint["size_bytes"] > 0
    assert body["architectures"] == [
        {
            "architecture": "logistic_regression_bandpower",
            "description": "logistic regression on window band powers",
            "checkpoint_count": 1,
            "datasets": ["chbmit"],
            "registered_models": [],
        }
    ]


def test_lab_matches_registry_and_manages_checkpoints(
    client: TestClient, lab_env: Path
) -> None:
    _write_lab_checkpoint(lab_env)
    _register(client, "seizure-chbmit-seed42", "seizure-chbmit/seed-42", activate=True)

    body = client.get(LAB_API).json()
    checkpoint = body["checkpoints"][0]
    assert checkpoint["registered_model_name"] == "seizure-chbmit-seed42"
    assert checkpoint["is_active"] is True
    assert body["active_model_id"] == "seizure-chbmit-seed42"
    assert body["architectures"][0]["registered_models"] == ["seizure-chbmit-seed42"]

    removed = client.delete(f"{MODELS_API}/seizure-chbmit-seed42")
    assert removed.status_code == 200, removed.text
    assert removed.json() == {
        "model_name": "seizure-chbmit-seed42",
        "unregistered": True,
        "was_active": True,
    }
    # Files stay on disk after unregistering.
    assert (lab_env / "seizure-chbmit" / "seed-42" / "model.pt").is_file()
    assert client.delete(f"{MODELS_API}/seizure-chbmit-seed42").status_code == 404
    after = client.get(LAB_API).json()
    assert after["registered_models"] == []
    assert after["active_model_id"] is None
    assert after["checkpoints"][0]["registered_model_name"] is None
    assert after["checkpoints"][0]["is_active"] is False


def test_lab_shows_stored_evaluation_history(
    client: TestClient, lab_env: Path
) -> None:
    from app.db.models import ResearchEvaluation
    from app.db.session import session_scope
    from datetime import datetime, timezone

    with session_scope() as db:
        db.add(
            ResearchEvaluation(
                id="eval-1",
                model_name="seizure-chbmit-seed42",
                model_version="0.1.0",
                architecture="logistic_regression_bandpower",
                dataset="chbmit",
                partition="test",
                seed=42,
                split_seed=42,
                threshold=0.05,
                processing_seconds=1.5,
                metrics=json.dumps({"headline": {"auroc": 0.81, "f1": 0.4}}),
                created_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            )
        )
    body = client.get(LAB_API).json()
    assert len(body["evaluations"]) == 1
    row = body["evaluations"][0]
    assert row["id"] == "eval-1"
    assert row["headline"]["auroc"] == 0.81
    assert row["seed"] == 42


def test_training_requires_admin_role(
    client: TestClient, lab_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {"recipe": "seizure-chbmit", "run_name": "lab-run-1", "seeds": [42]}

    disabled = client.post(f"{LAB_API}/training", json=payload)
    assert disabled.status_code == 403
    assert "NEUROGUARD_ADMIN_TOKEN" in disabled.json()["detail"]

    monkeypatch.setattr(settings, "admin_token", "secret-token")
    status = client.get(LAB_API).json()["training"]
    assert status["configured"] is True
    assert status["authorized"] is False

    missing = client.post(f"{LAB_API}/training", json=payload)
    assert missing.status_code == 403
    wrong = client.post(
        f"{LAB_API}/training", json=payload, headers={"X-Admin-Token": "wrong"}
    )
    assert wrong.status_code == 403
    assert "admin role" in wrong.json()["detail"]

    authorized = client.get(LAB_API, headers={"X-Admin-Token": "secret-token"})
    assert authorized.json()["training"]["authorized"] is True
    # No job was created by the rejected calls.
    assert authorized.json()["training_jobs"] == []


def test_authorized_training_launches_real_job(
    client: TestClient, lab_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "admin_token", "secret-token")
    monkeypatch.setattr(laboratory, "_features_ready", lambda model, dataset: True)
    calls: list[tuple] = []

    def fake_execute(recipe, output_dir, seeds, epochs):
        calls.append((recipe["id"], output_dir, seeds, epochs))

    monkeypatch.setattr(laboratory, "_execute_training", fake_execute)
    headers = {"X-Admin-Token": "secret-token"}
    payload = {
        "recipe": "seizure-chbmit",
        "run_name": "lab-run-1",
        "seeds": [42, 43],
        "epochs": 5,
    }
    created = client.post(f"{LAB_API}/training", json=payload, headers=headers)
    assert created.status_code == 202, created.text
    job = created.json()
    # The fake job can finish before the response is parsed.
    assert job["status"] in {"running", "completed"}
    assert job["output_folder"] == "runs/lab-run-1"

    finished = _wait_job(client, job["id"], "secret-token")
    assert finished["status"] == "completed"
    assert calls == [
        ("seizure-chbmit", (lab_env / "runs" / "lab-run-1"), [42, 43], 5)
    ]
    assert (lab_env / "runs" / "lab-run-1").is_dir()

    duplicate = client.post(f"{LAB_API}/training", json=payload, headers=headers)
    assert duplicate.status_code == 409


@pytest.mark.parametrize(
    "payload",
    [
        {"recipe": "unknown", "run_name": "ok", "seeds": [42]},
        {"recipe": "seizure-chbmit", "run_name": "../bad", "seeds": [42]},
        {"recipe": "seizure-chbmit", "run_name": "ok", "seeds": []},
        {"recipe": "seizure-chbmit", "run_name": "ok", "seeds": [1, 1]},
        {"recipe": "seizure-chbmit", "run_name": "ok", "seeds": [42], "epochs": 0},
    ],
)
def test_training_input_validation(
    client: TestClient,
    lab_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: dict,
) -> None:
    monkeypatch.setattr(settings, "admin_token", "secret-token")
    response = client.post(
        f"{LAB_API}/training", json=payload, headers={"X-Admin-Token": "secret-token"}
    )
    assert response.status_code == 422, response.text


def test_training_needs_exported_features(
    client: TestClient, lab_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "admin_token", "secret-token")
    response = client.post(
        f"{LAB_API}/training",
        json={"recipe": "seizure-chbmit", "run_name": "lab-run-1", "seeds": [42]},
        headers={"X-Admin-Token": "secret-token"},
    )
    assert response.status_code == 422
    assert "Feature files" in response.json()["detail"]
