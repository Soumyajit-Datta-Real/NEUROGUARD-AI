"""Tests for the research evaluation script, storage and metrics endpoint."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from app.core.config import settings
from app.ml import evaluation
from fastapi.testclient import TestClient

from tests.edf_factory import write_edf
from tests.test_inference import (
    ANALYSES_API,
    MODEL_CHANNELS,
    _register,
    _wait,
    _write_checkpoint,
)

RESEARCH_API = "/api/v1/research"
REPORTS_API = "/api/v1/reports"

FEATURE_CHANNELS = list(MODEL_CHANNELS)
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]


@pytest.fixture()
def model_root() -> Iterator[Path]:
    """Start each report test with an empty registry inside the temp model dir."""
    root = settings.resolve(settings.model_dir)
    root.mkdir(parents=True, exist_ok=True)
    registry_file = root / "registry.json"
    if registry_file.exists():
        registry_file.unlink()
    yield root
    if registry_file.exists():
        registry_file.unlink()


def _write_features(root: Path) -> Path:
    """Write a small case feature export with two records and one seizure each."""
    windows_per_record = 10
    records = [
        {
            "path": "chb02/chb02_01.edf",
            "duration_seconds": 11.0,
            "seizures": [[2.0, 7.0]],
        },
        {
            "path": "chb02/chb02_02.edf",
            "duration_seconds": 11.0,
            "seizures": [[2.0, 7.0]],
        },
    ]
    x_blocks = []
    y_blocks = []
    record_blocks = []
    onset_blocks = []
    subject_blocks = []
    for record in records:
        rel_path = record["path"]
        onsets = np.arange(windows_per_record, dtype=np.float64)
        x = np.zeros((windows_per_record, len(FEATURE_CHANNELS), len(BANDS)), dtype=np.float32)
        y = np.full(windows_per_record, "background", dtype=object)
        seizure_start, seizure_end = record["seizures"][0]
        for index, onset in enumerate(onsets):
            center = float(onset) + 1.0
            if seizure_start <= center <= seizure_end:
                y[index] = "seizure"
                x[index, 0, 0] = 4.0  # first channel, delta band
        x_blocks.append(x)
        y_blocks.append(y.astype(str))
        record_blocks.extend([rel_path] * windows_per_record)
        onset_blocks.append(onsets)
        subject_blocks.extend(["chb02"] * windows_per_record)
    case_dir = root / "chb02"
    case_dir.mkdir(parents=True, exist_ok=True)
    y_all = np.concatenate(y_blocks)
    np.savez_compressed(
        case_dir / "features.npz",
        X=np.concatenate(x_blocks),
        y=y_all,
        groups=np.asarray(record_blocks),
        onsets=np.concatenate(onset_blocks),
        subjects=np.asarray(subject_blocks),
    )
    (case_dir / "meta.json").write_text(
        json.dumps(
            {
                "dataset": "chbmit",
                "case": "chb02",
                "config": {"window_seconds": 2.0, "stride_seconds": 1.0},
                "sampling_rate": 256.0,
                "channels": FEATURE_CHANNELS,
                "bands": BANDS,
                "records": records,
                "label_counts": {
                    "background": int(np.sum(y_all == "background")),
                    "seizure": int(np.sum(y_all == "seizure")),
                },
            }
        ),
        encoding="utf-8",
    )
    return root


def _write_eval_checkpoint(folder: Path) -> Path:
    _write_checkpoint(
        folder,
        threshold=0.5,
        bias=(2.0, -2.0),
        event_config={"smooth_windows": 1},
    )
    checkpoint = torch.load(folder / "model.pt", weights_only=False)
    features = len(FEATURE_CHANNELS) * len(BANDS)
    weights = torch.zeros((2, features), dtype=torch.float32)
    weights[1, 0] = 10.0
    checkpoint["state_dict"]["weight"] = weights
    checkpoint["split"] = {
        "seed": 42,
        "cases": {"train": [], "validation": [], "test": ["chb02"]},
    }
    checkpoint["threshold"] = 0.5
    torch.save(checkpoint, folder / "model.pt")
    return folder


def test_evaluate_model_returns_measured_window_event_and_error_metrics(
    tmp_path: Path,
) -> None:
    features = _write_features(tmp_path / "features")
    checkpoint = _write_eval_checkpoint(tmp_path / "model")
    payload = evaluation.evaluate_model(
        features,
        checkpoint / "model.pt",
        model_name="toy",
        model_version="1.0",
        n_boot=20,
        bootstrap_seed=3,
    )
    window = payload["window_metrics"]
    assert window["samples"] == 20
    assert window["positives"] == 12
    assert window["negatives"] == 8
    assert window["auroc"] == 1.0
    assert window["auprc"] == 1.0
    assert window["true_positive"] + window["false_negative"] == 12
    assert window["precision"] == 1.0
    assert window["sensitivity"] == 1.0
    assert window["specificity"] == 1.0
    assert window["f1"] == 1.0
    assert window["confusion_matrix"][0][0] == 8
    assert window["confusion_matrix"][1][1] == 12
    assert len(window["roc_curve"]["fpr"]) > 1
    assert len(window["precision_recall_curve"]["recall"]) > 1

    events = payload["event_metrics"]
    assert events["seizures"] == 2
    assert events["detected"] == 2
    assert events["sensitivity"] == 1.0
    assert events["precision"] == 1.0
    assert events["f1"] == 1.0
    assert events["false_alarms"] == 0
    assert events["false_alarms_per_hour"] == 0.0
    assert events["detection_delay_seconds"] is not None

    assert payload["processing_seconds"] > 0
    assert len(payload["per_subject"]) == 1
    assert payload["per_subject"][0]["subject"] == "chb02"
    assert len(payload["per_recording"]) == 2
    assert payload["error_analysis"]["missed_seizures"] == []
    assert payload["error_analysis"]["false_alarm_events"] == []
    assert 0.0 < payload["calibration"]["brier_score"] < 0.01
    assert payload["confidence_intervals"]["window_metrics"]["auroc"] == [1.0, 1.0]
    assert payload["confidence_intervals"]["event_metrics"]["sensitivity"] == [1.0, 1.0]


def test_research_metrics_endpoint_reads_stored_evaluations(
    client: TestClient, tmp_path: Path
) -> None:
    features = _write_features(tmp_path / "features")
    checkpoint = _write_eval_checkpoint(tmp_path / "model")

    empty = client.get(f"{RESEARCH_API}/metrics")
    assert empty.status_code == 200
    body = empty.json()
    assert body["total"] == 0
    assert body["evaluations"] == []
    assert body["selected"] is None
    assert body["disclaimer"] == "Research finding only. Not a medical diagnosis."
    assert "evaluation script" in body["note"]

    payload = evaluation.evaluate_model(
        features,
        checkpoint / "model.pt",
        model_name="toy",
        model_version="1.0",
        n_boot=10,
    )
    from app.db.session import session_scope

    with session_scope() as db:
        row = evaluation.store_evaluation(
            db,
            payload,
            model_name="toy",
            model_version="1.0",
            seed=42,
            split_seed=42,
        )
        evaluation_id = row.id

    response = client.get(f"{RESEARCH_API}/metrics")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total"] == 1
    assert body["latest_evaluation_id"] == evaluation_id
    assert body["selected"]["id"] == evaluation_id
    assert body["selected"]["metrics"]["window_metrics"]["auroc"] == 1.0
    assert body["selected"]["confidence_intervals"]["window_metrics"]["auroc"] == [1.0, 1.0]
    assert body["evaluations"][0]["headline"]["false_alarms_per_hour"] == 0.0
    assert body["comparison"][0]["model_name"] == "toy"
    assert body["model_summaries"] == [
        {
            "model_name": "toy",
            "model_version": "1.0",
            "dataset": "chbmit",
            "partition": "test",
            "evaluation_count": 1,
            "mean_event_sensitivity": 1.0,
            "mean_event_f1": 1.0,
            "mean_false_alarms_per_hour": 0.0,
        }
    ]

    missing = client.get(
        f"{RESEARCH_API}/metrics", params={"evaluation_id": "missing"}
    )
    assert missing.status_code == 404


def _completed_analysis(client: TestClient, model_root: Path) -> str:
    _write_checkpoint(model_root / "toy" / "seed-42")
    _register(client, "toy-seizure", "toy/seed-42", activate=True)
    path = model_root / "tmp" / "report.edf"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_edf(
        path,
        channels=MODEL_CHANNELS,
        duration_seconds=8.0,
        annotations=[(0.0, 8.0, "Seizure")],
    )
    with path.open("rb") as handle:
        upload = client.post(
            "/api/v1/eeg/upload",
            files={"file": (path.name, handle, "application/octet-stream")},
            data={"dataset_source": "upload", "subject_ref": "chb02"},
        )
    assert upload.status_code == 201, upload.text
    recording_id = upload.json()["id"]
    imported = client.post(f"/api/v1/eeg/{recording_id}/annotations/import")
    assert imported.status_code == 200, imported.text
    assert imported.json()["annotation_count"] == 1
    created = client.post(
        f"{ANALYSES_API}",
        json={"recording_id": recording_id, "acknowledge_experimental": True},
    )
    assert created.status_code == 201, created.text
    analysis = _wait(client, created.json()["id"])
    assert analysis["status"] == "completed", analysis
    return analysis["id"]


def test_report_generation_download_and_listing(
    client: TestClient, model_root: Path
) -> None:
    analysis_id = _completed_analysis(client, model_root)
    created = client.post(f"{ANALYSES_API}/{analysis_id}/report")
    assert created.status_code == 201, created.text
    report = created.json()
    assert report["analysis_id"] == analysis_id
    assert report["model_name"] == "toy-seizure"
    assert report["download_url"].startswith(f"{REPORTS_API}/")
    assert report["disclaimer"] == "Research finding only. Not a medical diagnosis."
    assert report["size_bytes"] > 1000
    from app.db.session import session_scope
    from app.reports.service import build_report_context

    with session_scope() as db:
        context = build_report_context(db, analysis_id)
    assert context["recording"]["checksum_sha256"]
    assert context["provenance"]["transformations_applied"] == []
    assert context["model"]["research_status"] == "experimental"
    assert context["model"]["experimental_acknowledged"] is True

    listed = client.get(REPORTS_API)
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["reports"][0]["id"] == report["id"]

    downloaded = client.get(f"{REPORTS_API}/{report['id']}/download")
    assert downloaded.status_code == 200, downloaded.text
    assert downloaded.headers["content-type"] == "application/pdf"
    assert downloaded.content.startswith(b"%PDF")
    assert b"Research finding only. Not a medical diagnosis." in downloaded.content

    missing = client.post(f"{ANALYSES_API}/missing/report")
    assert missing.status_code == 404
    assert client.get(f"{REPORTS_API}/missing/download").status_code == 404


def test_report_needs_a_completed_analysis(client: TestClient, model_root: Path) -> None:
    _write_checkpoint(model_root / "toy" / "seed-42")
    _register(client, "toy-seizure", "toy/seed-42", activate=True)
    path = model_root / "tmp" / "queued.edf"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_edf(path, channels=MODEL_CHANNELS, duration_seconds=4.0)
    with path.open("rb") as handle:
        upload = client.post(
            "/api/v1/eeg/upload",
            files={"file": (path.name, handle, "application/octet-stream")},
            data={"dataset_source": "upload"},
        )
    analysis = client.post(
        f"{ANALYSES_API}",
        json={
            "recording_id": upload.json()["id"],
            "acknowledge_experimental": True,
        },
    ).json()
    # Wait for completion, then point at a non-completed missing analysis.
    _wait(client, analysis["id"])
    assert client.post(f"{ANALYSES_API}/unknown/report").status_code == 404
    # A failed analysis cannot be reported either.
    from app.db.models import Analysis
    from app.db.session import session_scope

    with session_scope() as db:
        row = db.get(Analysis, analysis["id"])
        row.analysis_status = "failed"
    failed = client.post(f"{ANALYSES_API}/{analysis['id']}/report")
    assert failed.status_code == 409
    assert "completed analysis" in failed.json()["detail"]


