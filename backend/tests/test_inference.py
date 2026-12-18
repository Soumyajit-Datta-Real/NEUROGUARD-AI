"""Tests for the model registry, inference pipeline and analysis job queue."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from app.core.config import settings
from app.inference import predictor
from fastapi.testclient import TestClient

from tests.edf_factory import write_edf

MODELS_API = "/api/v1/models"
EEG_API = "/api/v1/eeg"
ANALYSES_API = "/api/v1/analyses"
MODEL_CHANNELS = ("FP1-F7", "FP2-F8", "C3-P3", "C4-P4")


@pytest.fixture()
def model_root() -> Iterator[Path]:
    """Start each test with an empty registry inside the temporary model dir."""
    root = settings.resolve(settings.model_dir)
    root.mkdir(parents=True, exist_ok=True)
    registry_file = root / "registry.json"
    if registry_file.exists():
        registry_file.unlink()
    yield root
    if registry_file.exists():
        registry_file.unlink()


def _write_checkpoint(
    folder: Path,
    *,
    channels: tuple[str, ...] = MODEL_CHANNELS,
    threshold: float = 0.5,
    bias: tuple[float, float] = (0.0, 1.0),
    event_config: dict | None = None,
    weights: list[list[float]] | None = None,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    features = len(channels) * 5
    weight_tensor = (
        torch.tensor(weights, dtype=torch.float32)
        if weights is not None
        else torch.zeros(2, features)
    )
    torch.save(
        {
            "state_dict": {
                "weight": weight_tensor,
                "bias": torch.tensor(bias, dtype=torch.float32),
            },
            "feature_mean": np.zeros(features, dtype=np.float32),
            "feature_std": np.ones(features, dtype=np.float32),
            "labels": ["background", "seizure"],
            "threshold": threshold,
            "input_shape": [len(channels), 5],
            "channels": list(channels),
            "config": {
                "epochs": 200,
                "seed": 42,
                "split_seed": 42,
                "smooth_windows": 3,
                "min_event_seconds": 4.0,
                "merge_gap_seconds": 1.0,
                **(event_config or {}),
            },
            "cases": ["chb02"],
            "split": {"train": [], "validation": [], "test": []},
        },
        folder / "model.pt",
    )
    metrics = {
        "dataset": "chbmit",
        "model": "logistic regression on window band powers",
        "note": "Test metrics come from held-out patients only.",
        "test": {
            "patients": 3,
            "records": 9,
            "hours": 7.92,
            "seizures": 9,
            "detected": 9,
            "sensitivity": 1.0,
            "false_alarms": 613,
            "false_alarms_per_hour": 77.41,
            "window_balanced_accuracy": 0.679,
            "window_accuracy": 0.377,
            "detection_delay_seconds": {"median": -1.0},
        },
    }
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return folder


def _register(
    client: TestClient,
    model_name: str,
    model_dir: str,
    *,
    activate: bool = False,
    version: str = "0.1.0",
) -> dict:
    response = client.post(
        f"{MODELS_API}/register",
        json={
            "model_name": model_name,
            "version": version,
            "model_dir": model_dir,
            "activate": activate,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def _upload(
    client: TestClient,
    tmp_path: Path,
    *,
    channels: tuple[str, ...] = ("Fp1-F7", "Fp2-F8", "C3-P3", "C4-P4"),
    duration_seconds: float = 8.0,
    sampling_frequency: float = 256.0,
    name: str = "record.edf",
) -> tuple[str, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = write_edf(
        tmp_path / name,
        channels=channels,
        duration_seconds=duration_seconds,
        sampling_frequency=sampling_frequency,
    )
    with path.open("rb") as handle:
        response = client.post(
            f"{EEG_API}/upload",
            files={"file": (path.name, handle, "application/octet-stream")},
            data={"dataset_source": "upload"},
        )
    assert response.status_code == 201, response.text
    return response.json()["id"], path


def _wait(client: TestClient, analysis_id: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    body: dict = {}
    while time.monotonic() < deadline:
        response = client.get(f"{ANALYSES_API}/{analysis_id}")
        assert response.status_code == 200, response.text
        body = response.json()
        if body["status"] in {"completed", "failed"}:
            return body
        time.sleep(0.05)
    raise AssertionError(f"Analysis did not finish in time: {body}")


def _create_analysis(
    client: TestClient, recording_id: str, *, model_name: str | None = None
):
    payload: dict[str, str | bool] = {
        "recording_id": recording_id,
        "acknowledge_experimental": True,
    }
    if model_name:
        payload["model_name"] = model_name
    return client.post(ANALYSES_API, json=payload)


def test_registry_is_empty_at_start(client: TestClient, model_root: Path) -> None:
    response = client.get(MODELS_API)
    assert response.status_code == 200
    body = response.json()
    assert body["models"] == []
    assert body["active_model_id"] is None
    assert "No model is registered" in body["note"]


def test_register_and_activate_model(client: TestClient, model_root: Path) -> None:
    _write_checkpoint(model_root / "toy" / "seed-42")
    entry = _register(client, "toy-seizure", "toy/seed-42", activate=False)

    assert entry["model_name"] == "toy-seizure"
    assert entry["architecture"] == "logistic_regression_bandpower"
    assert entry["version"] == "0.1.0"
    assert entry["checkpoint_location"] == "toy/seed-42/model.pt"
    assert entry["training_dataset"] == "chbmit"
    assert entry["channels"] == list(MODEL_CHANNELS)
    assert entry["threshold"] == 0.5
    assert entry["event_config"] == {
        "smooth_windows": 3,
        "min_event_seconds": 4.0,
        "merge_gap_seconds": 1.0,
    }
    assert entry["feature_spec"]["window_seconds"] == 2.0
    assert entry["feature_spec"]["stride_seconds"] == 1.0
    assert entry["feature_spec"]["sampling_rate"] == 256.0
    assert entry["feature_spec"]["bands"] == ["delta", "theta", "alpha", "beta", "gamma"]
    assert entry["evaluation_metadata"]["test"]["sensitivity"] == 1.0
    assert entry["is_active"] is False

    listed = client.get(MODELS_API).json()
    assert [model["model_name"] for model in listed["models"]] == ["toy-seizure"]
    assert listed["active_model_id"] is None
    assert "research findings" in listed["note"].lower()

    activated = client.post(f"{MODELS_API}/toy-seizure/activate")
    assert activated.status_code == 200
    assert activated.json()["is_active"] is True
    listed = client.get(MODELS_API).json()
    assert listed["active_model_id"] == "toy-seizure"
    assert listed["models"][0]["is_active"] is True

    _write_checkpoint(model_root / "toy2" / "seed-42")
    _register(client, "toy-second", "toy2/seed-42", activate=False)
    client.post(f"{MODELS_API}/toy-second/activate")
    listed = client.get(MODELS_API).json()
    assert listed["active_model_id"] == "toy-second"
    flags = {model["model_name"]: model["is_active"] for model in listed["models"]}
    assert flags == {"toy-seizure": False, "toy-second": True}

    detail = client.get(f"{MODELS_API}/toy-second")
    assert detail.status_code == 200
    assert detail.json()["is_active"] is True


def test_register_rejects_bad_inputs(client: TestClient, model_root: Path) -> None:
    response = client.post(
        f"{MODELS_API}/register",
        json={"model_name": "toy", "version": "1", "model_dir": "../outside"},
    )
    assert response.status_code == 422
    assert "inside the model directory" in response.json()["detail"]

    response = client.post(
        f"{MODELS_API}/register",
        json={"model_name": "toy", "version": "1", "model_dir": "missing/folder"},
    )
    assert response.status_code == 422
    assert "not found" in response.json()["detail"]

    empty = model_root / "empty"
    empty.mkdir(parents=True)
    response = client.post(
        f"{MODELS_API}/register",
        json={"model_name": "toy", "version": "1", "model_dir": "empty"},
    )
    assert response.status_code == 422
    assert "No model.pt" in response.json()["detail"]

    broken = model_root / "broken"
    broken.mkdir(parents=True)
    (broken / "model.pt").write_text("not a checkpoint", encoding="utf-8")
    response = client.post(
        f"{MODELS_API}/register",
        json={"model_name": "toy", "version": "1", "model_dir": "broken"},
    )
    assert response.status_code == 422
    assert "could not be loaded" in response.json()["detail"]

    response = client.post(
        f"{MODELS_API}/register",
        json={"model_name": "bad name", "version": "1", "model_dir": "empty"},
    )
    assert response.status_code == 422

    assert client.post(f"{MODELS_API}/unknown/activate").status_code == 404
    assert client.get(f"{MODELS_API}/unknown").status_code == 404


def test_register_rejects_checkpoint_without_threshold(
    client: TestClient, model_root: Path
) -> None:
    _write_checkpoint(model_root / "toy" / "seed-42")
    checkpoint = torch.load(
        model_root / "toy" / "seed-42" / "model.pt", weights_only=False
    )
    checkpoint.pop("threshold")
    torch.save(checkpoint, model_root / "toy" / "seed-42" / "model.pt")

    response = client.post(
        f"{MODELS_API}/register",
        json={"model_name": "toy", "version": "1", "model_dir": "toy/seed-42"},
    )
    assert response.status_code == 422
    assert "no threshold" in response.json()["detail"]


def test_analysis_needs_a_registered_model(client: TestClient, model_root: Path) -> None:
    recording_id, _ = _upload(client, model_root / "tmp")
    response = client.post(f"{ANALYSES_API}", json={"recording_id": recording_id})
    assert response.status_code == 409
    assert "No active model" in response.json()["detail"]

    response = client.post(
        f"{ANALYSES_API}",
        json={"recording_id": recording_id, "model_name": "missing"},
    )
    assert response.status_code == 404
    assert "not registered" in response.json()["detail"]

    response = client.post(f"{ANALYSES_API}", json={"recording_id": "missing"})
    assert response.status_code == 404


def test_experimental_analysis_requires_explicit_acknowledgement(
    client: TestClient, model_root: Path
) -> None:
    _write_checkpoint(model_root / "toy" / "seed-42")
    _register(client, "toy-seizure", "toy/seed-42", activate=True)
    recording_id, _ = _upload(client, model_root / "tmp")

    response = client.post(ANALYSES_API, json={"recording_id": recording_id})
    assert response.status_code == 409
    assert "experimental" in response.json()["detail"].lower()


def test_recording_compatibility_preflight_reports_exact_requirements(
    client: TestClient, model_root: Path
) -> None:
    _write_checkpoint(model_root / "toy" / "seed-42")
    _register(client, "toy-seizure", "toy/seed-42")
    recording_id, _ = _upload(client, model_root / "tmp")

    compatible = client.get(
        f"{EEG_API}/{recording_id}/compatibility",
        params={"model_name": "toy-seizure"},
    )
    assert compatible.status_code == 200, compatible.text
    body = compatible.json()
    assert body["compatible"] is True
    assert body["required_sampling_frequency"] == 256.0
    assert body["missing_channels"] == []
    assert body["transformations_applied"] == []

    slow_id, _ = _upload(
        client,
        model_root / "tmp",
        sampling_frequency=128.0,
        name="slow.edf",
    )
    incompatible = client.get(
        f"{EEG_API}/{slow_id}/compatibility",
        params={"model_name": "toy-seizure"},
    )
    assert incompatible.status_code == 200
    body = incompatible.json()
    assert body["compatible"] is False
    assert any(
        "needs a recording at 256 Hz" in item
        for item in body["blocking_reasons"]
    )
    assert body["transformations_applied"] == []

    short_id, _ = _upload(
        client,
        model_root / "tmp",
        duration_seconds=1.0,
        name="short.edf",
    )
    short = client.get(
        f"{EEG_API}/{short_id}/compatibility",
        params={"model_name": "toy-seizure"},
    ).json()
    assert short["compatible"] is False
    assert any("at least 2 seconds" in item for item in short["blocking_reasons"])
    rejected = _create_analysis(
        client, short_id, model_name="toy-seizure"
    )
    assert rejected.status_code == 422
    assert "at least 2 seconds" in rejected.json()["detail"]


def test_compatibility_rejects_mixed_model_channel_rates(
    client: TestClient, model_root: Path
) -> None:
    _write_checkpoint(model_root / "toy" / "seed-42")
    entry = _register(client, "toy-seizure", "toy/seed-42")
    report = predictor.compatibility_report(
        "EDF+",
        256.0,
        list(MODEL_CHANNELS),
        entry,
        channel_sampling_frequencies={
            MODEL_CHANNELS[0]: 128.0,
            **{name: 256.0 for name in MODEL_CHANNELS[1:]},
        },
    )
    assert report["compatible"] is False
    assert any(
        "Automatic resampling is not enabled" in item
        for item in report["blocking_reasons"]
    )


def test_research_status_requires_admin_and_held_out_evidence(
    client: TestClient, model_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_checkpoint(model_root / "toy" / "seed-42")
    _register(client, "toy-seizure", "toy/seed-42", activate=True)
    endpoint = f"{MODELS_API}/toy-seizure/research-status"
    payload = {
        "research_status": "validated",
        "rationale": "Reviewed held-out patient evaluation metrics.",
    }

    assert client.patch(endpoint, json=payload).status_code == 403
    monkeypatch.setattr(settings, "admin_token", "review-token")
    validated = client.patch(
        endpoint,
        json=payload,
        headers={"X-Admin-Token": "review-token"},
    )
    assert validated.status_code == 200, validated.text
    assert validated.json()["research_status"] == "validated"

    recording_id, _ = _upload(client, model_root / "tmp")
    accepted = client.post(ANALYSES_API, json={"recording_id": recording_id})
    assert accepted.status_code == 201, accepted.text
    assert _wait(client, accepted.json()["id"])["status"] == "completed"

    unusable = client.patch(
        endpoint,
        json={
            "research_status": "unusable",
            "rationale": "Checkpoint compatibility is broken.",
        },
        headers={"X-Admin-Token": "review-token"},
    )
    assert unusable.status_code == 200
    assert client.get(MODELS_API).json()["active_model_id"] is None
    assert client.post(f"{MODELS_API}/toy-seizure/activate").status_code == 409


def test_analysis_rejects_incompatible_recording(
    client: TestClient, model_root: Path
) -> None:
    _write_checkpoint(
        model_root / "toy" / "seed-42", channels=("FP1-F7", "F7-T7")
    )
    _register(client, "toy-seizure", "toy/seed-42", activate=True)

    recording_id, _ = _upload(client, model_root / "tmp")
    response = _create_analysis(client, recording_id)
    assert response.status_code == 422
    assert "missing model channels" in response.json()["detail"]
    assert "F7-T7" in response.json()["detail"]

    slow_id, _ = _upload(
        client,
        model_root / "tmp",
        sampling_frequency=128.0,
        name="slow.edf",
    )
    response = _create_analysis(client, slow_id)
    assert response.status_code == 422
    assert "needs a recording at 256 Hz" in response.json()["detail"]

    csv_path = model_root / "tmp" / "record.csv"
    csv_path.write_text(
        "time,FP1-F7,FP2-F8,C3-P3,C4-P4\n"
        + "\n".join(f"{i},0,0,0,0" for i in range(300)),
        encoding="utf-8",
    )
    with csv_path.open("rb") as handle:
        upload = client.post(
            f"{EEG_API}/upload",
            files={"file": (csv_path.name, handle, "text/csv")},
            data={"dataset_source": "upload", "sampling_rate": "256"},
        )
    assert upload.status_code == 201, upload.text
    csv_id = upload.json()["id"]
    response = _create_analysis(client, csv_id)
    assert response.status_code == 422
    assert "EDF" in response.json()["detail"]


def test_analysis_job_completes_with_candidate_events(
    client: TestClient, model_root: Path, upload_root: Path
) -> None:
    _write_checkpoint(model_root / "toy" / "seed-42")
    _register(client, "toy-seizure", "toy/seed-42", activate=True)
    recording_id, _ = _upload(client, model_root / "tmp", duration_seconds=8.0)
    detail_before = client.get(f"{EEG_API}/{recording_id}").json()
    stored = upload_root / detail_before["storage_location"]
    before_hash = hashlib.sha256(stored.read_bytes()).hexdigest()

    response = _create_analysis(client, recording_id)
    assert response.status_code == 201, response.text
    created = response.json()
    assert created["recording_id"] == recording_id
    assert created["model_name"] == "toy-seizure"
    assert created["model_version"] == "0.1.0"
    assert created["research_status"] == "experimental"
    assert created["status"] in {"queued", "running", "completed"}
    assert created["disclaimer"].startswith("Research finding only")

    body = _wait(client, created["id"])
    assert body["status"] == "completed", body
    assert body["research_status"] == "experimental"
    assert body["error_message"] is None
    assert body["event_count"] == 1
    assert len(body["events"]) == 1
    event = body["events"][0]
    # 8 s record, 2 s windows every 1 s -> 7 windows. All have probability
    # softmax([0, 1]) = 0.731058..., above the 0.5 threshold, so one event
    # covers the whole record.
    assert event["start_time"] == 0.0
    assert event["end_time"] == 8.0
    assert event["predicted_class"] == "seizure"
    assert abs(event["model_score"] - 0.731059) < 1e-5
    # Uncertainty is the scaled binary entropy of the event score.
    score = event["model_score"]
    import math

    expected = -score * math.log2(score) - (1 - score) * math.log2(1 - score)
    assert event["uncertainty"] == pytest.approx(expected, abs=1e-5)
    # Zero weights give no positive channel contribution.
    assert event["relevant_channels"] == []
    assert body["scoring"]["windows_scored"] == 7
    assert body["scoring"]["positive_windows"] == 7
    assert body["scoring"]["event_count"] == 1
    assert body["scoring"]["duration_seconds"] == 8.0
    assert abs(body["scoring"]["max_smoothed_probability"] - 0.731059) < 1e-5
    assert body["scoring"]["threshold"] == 0.5
    quality = body["scoring"]["quality"]
    assert quality["windows_checked"] == 7
    assert "flat_std_uv" in quality["thresholds"]

    channels = client.get(f"{EEG_API}/{recording_id}/channels").json()
    assert channels["channel_count"] == 4

    listed = client.get(ANALYSES_API).json()
    assert listed["total"] == 1
    assert listed["analyses"][0]["id"] == created["id"]
    assert listed["analyses"][0]["event_count"] == 1
    assert listed["analyses"][0]["recording_filename"] == "record.edf"

    recording = client.get(f"{EEG_API}/{recording_id}").json()
    assert recording["processing_status"] == "analyzed"
    assert hashlib.sha256(stored.read_bytes()).hexdigest() == before_hash


def test_event_carries_uncertainty_and_relevant_channels(
    client: TestClient, model_root: Path
) -> None:
    features = len(MODEL_CHANNELS) * 5
    weights = [[0.0] * features, [0.0] * features]
    weights[1][0] = 10.0  # first channel, delta band
    _write_checkpoint(
        model_root / "weighted" / "seed-42",
        bias=(0.0, 0.0),
        weights=weights,
    )
    _register(client, "weighted-model", "weighted/seed-42", activate=True)
    recording_id, _ = _upload(client, model_root / "tmp", duration_seconds=6.0)

    response = _create_analysis(client, recording_id)
    assert response.status_code == 201, response.text
    body = _wait(client, response.json()["id"])
    assert body["status"] == "completed", body
    assert len(body["events"]) == 1
    event = body["events"][0]
    assert event["model_score"] > 0.5
    assert 0.0 <= event["uncertainty"] <= 1.0
    channels = event["relevant_channels"]
    assert isinstance(channels, list) and channels
    assert channels[0]["channel"] == MODEL_CHANNELS[0]
    assert channels[0]["contribution"] > 0
    assert sum(item["share"] for item in channels) == pytest.approx(1.0, abs=1e-3)


def test_analysis_with_silent_model_has_no_events(
    client: TestClient, model_root: Path
) -> None:
    _write_checkpoint(model_root / "silent" / "seed-42", bias=(2.0, -2.0))
    _register(client, "silent-model", "silent/seed-42", activate=True)
    recording_id, _ = _upload(client, model_root / "tmp", duration_seconds=4.0)

    response = _create_analysis(client, recording_id)
    assert response.status_code == 201, response.text
    body = _wait(client, response.json()["id"])

    assert body["status"] == "completed", body
    assert body["events"] == []
    assert body["event_count"] == 0
    assert body["scoring"]["windows_scored"] == 3
    assert body["scoring"]["positive_windows"] == 0
    assert body["scoring"]["max_smoothed_probability"] < 0.05


def test_analysis_can_choose_a_registered_model(
    client: TestClient, model_root: Path
) -> None:
    _write_checkpoint(model_root / "a" / "seed-42")
    _write_checkpoint(model_root / "b" / "seed-42", bias=(2.0, -2.0))
    _register(client, "model-a", "a/seed-42", activate=True)
    _register(client, "model-b", "b/seed-42", activate=False)
    recording_id, _ = _upload(client, model_root / "tmp", duration_seconds=4.0)

    response = _create_analysis(client, recording_id, model_name="model-b")
    assert response.status_code == 201, response.text
    assert response.json()["model_name"] == "model-b"
    body = _wait(client, response.json()["id"])
    assert body["status"] == "completed"
    assert body["model_name"] == "model-b"
    assert body["events"] == []


def test_failed_inference_marks_the_job_failed(
    client: TestClient, model_root: Path
) -> None:
    _write_checkpoint(model_root / "toy" / "seed-42")
    _register(client, "toy-seizure", "toy/seed-42", activate=True)
    (model_root / "toy" / "seed-42" / "model.pt").unlink()
    recording_id, _ = _upload(client, model_root / "tmp", duration_seconds=4.0)

    response = _create_analysis(client, recording_id)
    assert response.status_code == 201, response.text
    body = _wait(client, response.json()["id"])

    assert body["status"] == "failed"
    assert body["events"] == []
    assert "checkpoint is missing" in body["error_message"]
    assert body["completed_at"] is not None
    assert client.get(f"{EEG_API}/{recording_id}").json()["processing_status"] == "ready"


def _write_context_checkpoint(
    folder: Path,
    *,
    ptp_limit: float = 2000.0,
    temperature: float = 2.0,
    model_type: str = "logistic",
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    channels = list(MODEL_CHANNELS)
    features = len(channels) * 10
    feature_config = {
        "window_seconds": 2.0,
        "stride_seconds": 1.0,
        "context_seconds": 8.0,
        "normalisation": "per_recording_robust_z",
        "artifact_flat_std_uv": 0.05,
        "artifact_ptp_limit_uv": ptp_limit,
        "sampling_rate": 256.0,
        "low_cut": 0.5,
        "high_cut": 45.0,
        "notch_freq": 60.0,
        "bands": ["delta", "theta", "alpha", "beta", "gamma"],
    }
    checkpoint: dict = {
        "feature_mean": np.zeros(features, dtype=np.float32),
        "feature_std": np.ones(features, dtype=np.float32),
        "labels": ["background", "seizure"],
        "threshold": 0.5,
        "input_shape": [len(channels), 10],
        "channels": channels,
        "config": {
            "epochs": 200,
            "seed": 42,
            "split_seed": 42,
            "smooth_windows": 3,
            "min_event_seconds": 4.0,
            "merge_gap_seconds": 1.0,
        },
        "cases": ["chb02"],
        "split": {"train": [], "validation": [], "test": []},
        "model_type": model_type,
        "temperature": temperature,
        "feature_config": feature_config,
    }
    if model_type == "xgboost":
        import xgboost as xgb

        rng = np.random.default_rng(5)
        booster = xgb.train(
            {"objective": "binary:logistic", "tree_method": "hist", "seed": 5},
            xgb.DMatrix(
                rng.random((40, features), dtype=np.float32),
                label=(rng.random(40) > 0.5).astype(np.float32),
            ),
            num_boost_round=2,
        )
        booster.save_model(str(folder / "booster.json"))
        checkpoint.update(
            {
                "architecture": "xgboost_bandpower",
                "booster_file": "booster.json",
                "best_rounds": 2,
            }
        )
    else:
        checkpoint.update(
            {
                "architecture": "logistic_regression_bandpower",
                "state_dict": {
                    "weight": torch.zeros(2, features, dtype=torch.float32),
                    "bias": torch.tensor([0.0, 1.0], dtype=torch.float32),
                },
            }
        )
    torch.save(checkpoint, folder / "model.pt")
    (folder / "metrics.json").write_text(
        json.dumps(
            {
                "dataset": "chbmit",
                "model": "logistic regression on window band powers",
                "architecture": checkpoint.get("architecture"),
                "test": {
                    "patients": 3,
                    "records": 9,
                    "hours": 7.92,
                    "seizures": 9,
                    "detected": 9,
                    "sensitivity": 1.0,
                    "false_alarms": 613,
                    "false_alarms_per_hour": 77.41,
                },
            }
        ),
        encoding="utf-8",
    )
    return folder


def test_analysis_uses_saved_context_features_and_temperature(
    client: TestClient, model_root: Path
) -> None:
    _write_context_checkpoint(model_root / "ctx" / "seed-42")
    entry = _register(client, "ctx-model", "ctx/seed-42", activate=True)
    assert entry["feature_spec"]["context_seconds"] == 8.0
    assert entry["feature_spec"]["normalisation"] == "per_recording_robust_z"
    assert entry["feature_spec"]["artifact_ptp_limit_uv"] == 2000.0
    recording_id, _ = _upload(client, model_root / "tmp", duration_seconds=8.0)

    response = _create_analysis(client, recording_id)
    assert response.status_code == 201, response.text
    body = _wait(client, response.json()["id"])

    assert body["status"] == "completed", body
    assert len(body["events"]) == 1
    # Bias difference 1 with temperature 2 gives sigmoid(0.5) = 0.622459.
    assert body["events"][0]["model_score"] == pytest.approx(0.622459, abs=1e-5)
    scoring = body["scoring"]
    assert scoring["context_seconds"] == 8.0
    assert scoring["normalisation"] == "per_recording_robust_z"
    assert scoring["temperature"] == 2.0
    assert scoring["artifact_windows"] == 0
    assert scoring["windows_scored"] == 7


def test_analysis_reports_artifact_rejection_when_all_windows_fail(
    client: TestClient, model_root: Path
) -> None:
    _write_context_checkpoint(model_root / "strict" / "seed-42", ptp_limit=1.0)
    _register(client, "strict-model", "strict/seed-42", activate=True)
    recording_id, _ = _upload(client, model_root / "tmp", duration_seconds=4.0)

    response = _create_analysis(client, recording_id)
    assert response.status_code == 201, response.text
    body = _wait(client, response.json()["id"])

    assert body["status"] == "failed"
    assert "artifact rule" in body["error_message"]


def test_analysis_runs_an_xgboost_checkpoint(client: TestClient, model_root: Path) -> None:
    _write_context_checkpoint(
        model_root / "xgb" / "seed-42", model_type="xgboost", temperature=1.0
    )
    entry = _register(client, "xgb-model", "xgb/seed-42", activate=True)
    assert entry["architecture"] == "xgboost_bandpower"
    recording_id, _ = _upload(client, model_root / "tmp", duration_seconds=8.0)

    response = _create_analysis(client, recording_id)
    assert response.status_code == 201, response.text
    body = _wait(client, response.json()["id"])

    assert body["status"] == "completed", body
    assert body["scoring"]["windows_scored"] == 7
    assert "Not available" in body["scoring"]["attribution_method"]
