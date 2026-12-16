"""Tests for stored annotations, comparison rules and viewer quality flags."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from app.core.config import settings
from app.db.models import ExpertAnnotation, WindowScore
from app.db.session import SessionLocal
from app.eeg.annotations import compare_intervals, compare_windows, read_annotations
from fastapi.testclient import TestClient
from sqlalchemy import select

from tests.edf_factory import write_edf
from tests.test_inference import (
    ANALYSES_API,
    EEG_API,
    MODEL_CHANNELS,
    _register,
    _upload,
    _wait,
    _write_checkpoint,
)


@pytest.fixture()
def model_root() -> Iterator[Path]:
    root = settings.resolve(settings.model_dir)
    root.mkdir(parents=True, exist_ok=True)
    registry_file = root / "registry.json"
    if registry_file.exists():
        registry_file.unlink()
    yield root
    if registry_file.exists():
        registry_file.unlink()


def _upload_annotated(
    client: TestClient,
    tmp_path: Path,
    *,
    annotations: tuple[tuple[float, float, str], ...],
    duration_seconds: float = 8.0,
    name: str = "annotated.edf",
) -> tuple[str, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = write_edf(
        tmp_path / name,
        channels=MODEL_CHANNELS,
        duration_seconds=duration_seconds,
        annotations=annotations,
    )
    with path.open("rb") as handle:
        response = client.post(
            f"{EEG_API}/upload",
            files={"file": (path.name, handle, "application/octet-stream")},
            data={"dataset_source": "upload"},
        )
    assert response.status_code == 201, response.text
    return response.json()["id"], path


def _stored_annotation_count(recording_id: str) -> int:
    with SessionLocal() as session:
        rows = session.scalars(
            select(ExpertAnnotation).where(
                ExpertAnnotation.recording_id == recording_id
            )
        ).all()
    return len(rows)


def _stored_window_scores(analysis_id: str) -> list[WindowScore]:
    with SessionLocal() as session:
        return list(
            session.scalars(
                select(WindowScore)
                .where(WindowScore.analysis_id == analysis_id)
                .order_by(WindowScore.onset, WindowScore.id)
            ).all()
        )


def test_compare_intervals_matches_and_separates() -> None:
    events = [
        {"start_time": 10.0, "end_time": 20.0},
        {"start_time": 40.0, "end_time": 50.0},
    ]
    annotations = [
        {"onset": 15.0, "duration": 10.0, "end": 25.0, "description": "Seizure"},
        {"onset": 80.0, "duration": 5.0, "end": 85.0, "description": "Seizure"},
    ]
    result = compare_intervals(events, annotations)
    assert result["summary"] == {
        "annotations": 2,
        "events": 2,
        "matched_annotations": 1,
        "missed_annotations": 1,
        "matched_events": 1,
        "extra_events": 1,
    }
    assert len(result["matches"]) == 1
    assert result["matches"][0]["overlap_seconds"] == 5.0
    assert result["matches"][0]["annotation_coverage"] == 0.5
    assert result["matches"][0]["event_coverage"] == 0.5
    assert result["missed_annotations"][0]["onset"] == 80.0
    assert result["extra_events"][0]["start_time"] == 40.0
    assert "overlap" in result["rule"]
    assert "Match mode any" in result["rule"]
    assert result["match_mode"] == "any"


def test_compare_intervals_touching_edges_do_not_match() -> None:
    events = [{"start_time": 10.0, "end_time": 20.0}]
    annotations = [{"onset": 20.0, "duration": 5.0, "end": 25.0, "description": "x"}]
    result = compare_intervals(events, annotations)
    assert result["matches"] == []
    assert len(result["missed_annotations"]) == 1
    assert len(result["extra_events"]) == 1


def test_compare_intervals_min_overlap() -> None:
    events = [{"start_time": 10.0, "end_time": 20.0}]
    annotations = [{"onset": 18.0, "duration": 4.0, "end": 22.0, "description": "x"}]
    assert compare_intervals(events, annotations, min_overlap_seconds=1.0)["matches"]
    assert not compare_intervals(
        events, annotations, min_overlap_seconds=3.0
    )["matches"]


def test_compare_intervals_coverage_rules_and_one_to_one() -> None:
    events = [{"start_time": 10.0, "end_time": 20.0}]
    annotations = [{"onset": 15.0, "duration": 10.0, "end": 25.0, "description": "x"}]
    # Overlap is 5 s: half of the event and half of the annotation.
    assert compare_intervals(
        events, annotations, min_annotation_coverage=0.5, min_event_coverage=0.5
    )["matches"]
    rejected_event = compare_intervals(
        events, annotations, min_event_coverage=0.6
    )
    assert rejected_event["matches"] == []
    assert len(rejected_event["missed_annotations"]) == 1
    assert len(rejected_event["extra_events"]) == 1
    assert "60% of the event" in rejected_event["rule"]
    assert compare_intervals(
        events, annotations, min_annotation_coverage=0.6
    )["matches"] == []

    overlapping_events = [{"start_time": 10.0, "end_time": 30.0}]
    two_annotations = [
        {"onset": 12.0, "duration": 8.0, "end": 20.0, "description": "A"},
        {"onset": 22.0, "duration": 6.0, "end": 28.0, "description": "B"},
    ]
    matched_all = compare_intervals(overlapping_events, two_annotations)
    assert matched_all["summary"]["matched_annotations"] == 2
    assert len(matched_all["matches"]) == 2

    matched_one = compare_intervals(
        overlapping_events, two_annotations, match_mode="one_to_one"
    )
    assert matched_one["summary"]["matched_annotations"] == 1
    assert matched_one["summary"]["missed_annotations"] == 1
    assert len(matched_one["matches"]) == 1
    # The largest overlap wins: A overlaps by 8 s, B by 6 s.
    assert matched_one["matches"][0]["description"] == "A"
    assert matched_one["missed_annotations"][0]["description"] == "B"
    assert "one-to-one" in matched_one["rule"].lower()


def test_compare_intervals_rejects_bad_rules() -> None:
    with pytest.raises(ValueError):
        compare_intervals([], [], min_overlap_seconds=-1)
    with pytest.raises(ValueError):
        compare_intervals([], [], min_annotation_coverage=1.5)
    with pytest.raises(ValueError):
        compare_intervals([], [], min_event_coverage=-0.1)
    with pytest.raises(ValueError):
        compare_intervals([], [], match_mode="other")


def test_compare_windows_uses_overlap_fraction() -> None:
    windows = [
        {"onset": 0.0, "end": 2.0, "probability": 0.9, "smoothed_probability": 0.9},
        {"onset": 1.0, "end": 3.0, "probability": 0.9, "smoothed_probability": 0.9},
        {"onset": 2.0, "end": 4.0, "probability": 0.1, "smoothed_probability": 0.1},
    ]
    annotations = [{"onset": 2.0, "duration": 4.0, "end": 6.0, "description": "x"}]
    half = compare_windows(
        windows, annotations, threshold=0.5, window_overlap_fraction=0.5
    )
    assert half["available"] is True
    assert half["expert_positive_windows"] == 2
    assert half["predicted_positive_windows"] == 2
    assert half["true_positive"] == 1
    assert half["false_positive"] == 1
    assert half["false_negative"] == 1
    assert half["true_negative"] == 0
    assert half["sensitivity"] == 0.5
    assert half["precision"] == 0.5
    assert "50%" in half["rule"]

    full = compare_windows(
        windows, annotations, threshold=0.5, window_overlap_fraction=1.0
    )
    assert full["expert_positive_windows"] == 1
    assert full["true_positive"] == 0
    assert full["false_positive"] == 2
    assert full["false_negative"] == 1
    assert full["sensitivity"] == 0.0


def test_read_annotations_on_plain_edf_is_empty(tmp_path: Path) -> None:
    path = write_edf(tmp_path / "plain.edf", duration_seconds=4.0)
    assert read_annotations(path, ".edf") == []
    assert read_annotations(path, ".csv") == []


def test_read_annotations_reads_edf_plus(tmp_path: Path) -> None:
    path = write_edf(
        tmp_path / "annotated.edf",
        duration_seconds=8.0,
        annotations=((2.0, 4.0, "Seizure"),),
    )
    items = read_annotations(path, ".edf")
    assert items == [
        {
            "onset": 2.0,
            "duration": 4.0,
            "end": 6.0,
            "description": "Seizure",
        }
    ]


def test_signal_view_reports_quality_flags(
    client: TestClient, tmp_path: Path
) -> None:
    recording_id, _ = _upload(client, tmp_path)
    body = client.get(f"{EEG_API}/{recording_id}/signal").json()
    quality = body["quality"]
    assert quality is not None
    assert len(quality["channels"]) == len(body["channels"])
    assert "flat_std_uv" in quality["thresholds"]
    for channel in quality["channels"]:
        assert channel["peak_to_peak"] >= 0.0
    # Synthetic EDF channels carry a sine wave plus noise, so none is flagged.
    assert quality["flagged_channels"] == []


def test_upload_imports_edf_annotations_into_database(
    client: TestClient, model_root: Path
) -> None:
    recording_id, _ = _upload_annotated(
        client,
        model_root / "tmp",
        annotations=((2.0, 4.0, "Seizure"), (7.0, 0.5, "Artifact")),
    )
    annotations = client.get(f"{EEG_API}/{recording_id}/annotations").json()
    assert annotations["annotation_count"] == 2
    assert [item["description"] for item in annotations["annotations"]] == [
        "Seizure",
        "Artifact",
    ]
    assert annotations["annotations"][0]["source"] == "edf"
    assert annotations["annotations"][0]["end"] == 6.0
    assert "database" in annotations["note"]
    assert _stored_annotation_count(recording_id) == 2

    # Remove the rows, then prove the import endpoint reads the file again.
    with SessionLocal() as session:
        rows = session.scalars(
            select(ExpertAnnotation).where(
                ExpertAnnotation.recording_id == recording_id
            )
        ).all()
        for row in rows:
            session.delete(row)
        session.commit()
    assert _stored_annotation_count(recording_id) == 0
    empty = client.get(f"{EEG_API}/{recording_id}/annotations").json()
    assert empty["annotation_count"] == 0
    assert "EDF+" in empty["note"]

    imported = client.post(f"{EEG_API}/{recording_id}/annotations/import")
    assert imported.status_code == 200, imported.text
    payload = imported.json()
    assert payload["annotation_count"] == 2
    assert "imported from the EDF+ file" in payload["note"]
    assert _stored_annotation_count(recording_id) == 2

    again = client.post(f"{EEG_API}/{recording_id}/annotations/import")
    assert again.status_code == 200
    assert again.json()["annotation_count"] == 2
    assert _stored_annotation_count(recording_id) == 2
    assert client.post(f"{EEG_API}/missing/annotations/import").status_code == 404


def test_chbmit_summary_annotations_import(
    client: TestClient, model_root: Path
) -> None:
    summary_dir = settings.resolve(settings.data_dir) / "chbmit" / "chb02"
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "chb02-summary.txt").write_text(
        "Data Sampling Rate: 256 Hz\n"
        "Channel 1: FP1-F7\n"
        "File Name: chb02_16.edf\n"
        "File Start Time: 09:31:46\n"
        "File End Time: 9:47:45\n"
        "Number of Seizures in File: 1\n"
        "Seizure Start Time: 1 seconds\n"
        "Seizure End Time: 3 seconds\n",
        encoding="utf-8",
    )
    folder = model_root / "tmp"
    folder.mkdir(parents=True, exist_ok=True)
    path = write_edf(
        folder / "chb02_16.edf",
        channels=MODEL_CHANNELS,
        duration_seconds=8.0,
    )
    with path.open("rb") as handle:
        response = client.post(
            f"{EEG_API}/upload",
            files={"file": (path.name, handle, "application/octet-stream")},
            data={"dataset_source": "chb-mit", "subject_ref": "chb02"},
        )
    assert response.status_code == 201, response.text
    recording_id = response.json()["id"]
    assert client.get(f"{EEG_API}/{recording_id}/annotations").json()["annotation_count"] == 0

    imported = client.post(f"{EEG_API}/{recording_id}/annotations/import")
    assert imported.status_code == 200, imported.text
    payload = imported.json()
    assert payload["annotation_count"] == 1
    assert payload["annotations"][0]["source"] == "chbmit-summary"
    assert payload["annotations"][0]["onset"] == 1.0
    assert payload["annotations"][0]["end"] == 3.0
    assert "CHB-MIT summary file" in payload["note"]
    stored = client.get(f"{EEG_API}/{recording_id}/annotations").json()
    assert stored["annotation_count"] == 1
    assert stored["annotations"][0]["description"] == "Seizure"

    forced_edf = client.post(
        f"{EEG_API}/{recording_id}/annotations/import",
        params={"source": "edf"},
    )
    assert forced_edf.status_code == 200
    assert forced_edf.json()["annotation_count"] == 0
    assert "EDF+ file contained no annotation" in forced_edf.json()["note"]

    forced_summary = client.post(
        f"{EEG_API}/{recording_id}/annotations/import",
        params={"source": "chbmit_summary"},
    )
    assert forced_summary.status_code == 200
    assert forced_summary.json()["annotation_count"] == 1

    (summary_dir / "chb02-summary.txt").unlink()
    absent = client.post(
        f"{EEG_API}/{recording_id}/annotations/import",
        params={"source": "chbmit_summary"},
    )
    assert absent.status_code == 422


def test_researcher_annotations_preserve_imported_sources(
    client: TestClient, model_root: Path
) -> None:
    recording_id, _ = _upload_annotated(
        client,
        model_root / "tmp",
        annotations=((1.0, 3.0, "Imported seizure"),),
        duration_seconds=8.0,
    )
    created = client.post(
        f"{EEG_API}/{recording_id}/annotations",
        json={"onset": 5.0, "duration": 1.0, "description": "Review mark"},
    )
    assert created.status_code == 201, created.text
    annotations = created.json()["annotations"]
    assert {item["source"] for item in annotations} == {"edf", "researcher"}
    researcher = next(item for item in annotations if item["source"] == "researcher")

    refreshed = client.post(f"{EEG_API}/{recording_id}/annotations/import")
    assert refreshed.status_code == 200
    stored = client.get(f"{EEG_API}/{recording_id}/annotations").json()
    assert stored["annotation_count"] == 2
    assert {item["source"] for item in stored["annotations"]} == {
        "edf",
        "researcher",
    }

    _write_checkpoint(model_root / "toy" / "seed-42")
    _register(client, "toy-seizure", "toy/seed-42", activate=True)
    analysis = client.post(
        ANALYSES_API,
        json={
            "recording_id": recording_id,
            "acknowledge_experimental": True,
        },
    )
    assert analysis.status_code == 201, analysis.text
    _wait(client, analysis.json()["id"])
    comparison_url = (
        f"{ANALYSES_API}/{analysis.json()['id']}/comparison"
    )
    expert_only = client.get(comparison_url).json()
    all_labels = client.get(
        comparison_url, params={"include_researcher_annotations": True}
    ).json()
    assert len(expert_only["annotations"]) == 1
    assert len(all_labels["annotations"]) == 2

    imported = next(
        item
        for item in stored["annotations"]
        if item["source"] == "edf"
    )
    protected = client.delete(
        f"{EEG_API}/{recording_id}/annotations/{imported['id']}"
    )
    assert protected.status_code == 409

    removed = client.delete(
        f"{EEG_API}/{recording_id}/annotations/{researcher['id']}"
    )
    assert removed.status_code == 200
    assert removed.json()["annotation_count"] == 1
    outside = client.post(
        f"{EEG_API}/{recording_id}/annotations",
        json={"onset": 7.5, "duration": 1.0, "description": "Outside recording"},
    )
    assert outside.status_code == 422


def test_annotations_and_comparison_endpoints(
    client: TestClient, model_root: Path
) -> None:
    recording_id, _ = _upload(client, model_root / "tmp", duration_seconds=8.0)
    annotations = client.get(f"{EEG_API}/{recording_id}/annotations").json()
    assert annotations["annotation_count"] == 0
    assert annotations["annotations"] == []
    assert "EDF+" in annotations["note"]

    _write_checkpoint(model_root / "toy" / "seed-42")
    _register(client, "toy-seizure", "toy/seed-42", activate=True)
    created = client.post(
        f"{ANALYSES_API}",
        json={"recording_id": recording_id, "acknowledge_experimental": True},
    ).json()
    _wait(client, created["id"])

    comparison = client.get(f"{ANALYSES_API}/{created['id']}/comparison")
    assert comparison.status_code == 200, comparison.text
    payload = comparison.json()
    assert payload["annotations_available"] is False
    assert payload["annotations"] == []
    assert payload["summary"]["annotations"] == 0
    assert payload["summary"]["events"] == 1
    assert payload["summary"]["extra_events"] == 1
    assert payload["summary"]["matched_events"] == 0
    assert payload["matches"] == []
    assert len(payload["extra_events"]) == 1
    assert payload["extra_events"][0]["start_time"] == 0.0
    assert payload["disclaimer"].startswith("Research finding only")
    window = payload["window_comparison"]
    assert window["available"] is False
    assert window["total_windows"] == 7
    assert "No expert annotation" in window["note"]
    assert client.get(f"{ANALYSES_API}/missing/comparison").status_code == 404


def test_comparison_rules_missed_extra_and_window_level(
    client: TestClient, model_root: Path
) -> None:
    _write_checkpoint(model_root / "toy" / "seed-42")
    _register(client, "toy-seizure", "toy/seed-42", activate=True)
    recording_id, _ = _upload_annotated(
        client,
        model_root / "tmp",
        annotations=((2.0, 4.0, "Seizure"),),
    )
    created = client.post(
        f"{ANALYSES_API}",
        json={"recording_id": recording_id, "acknowledge_experimental": True},
    ).json()
    assert created["status"] in {"queued", "running", "completed"}
    detail = _wait(client, created["id"])
    assert detail["status"] == "completed", detail
    analysis_id = created["id"]

    stored_windows = _stored_window_scores(analysis_id)
    assert len(stored_windows) == 7
    assert [round(item.onset, 3) for item in stored_windows] == [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
    ]
    assert all(item.positive for item in stored_windows)
    assert all(item.smoothed_probability > 0.7 for item in stored_windows)

    response = client.get(f"{ANALYSES_API}/{analysis_id}/comparison")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["annotations_available"] is True
    assert payload["summary"] == {
        "annotations": 1,
        "events": 1,
        "matched_annotations": 1,
        "missed_annotations": 0,
        "matched_events": 1,
        "extra_events": 0,
    }
    assert len(payload["matches"]) == 1
    assert payload["missed_annotations"] == []
    assert payload["extra_events"] == []
    match = payload["matches"][0]
    assert match["event_index"] == 0
    assert match["annotation_index"] == 0
    assert match["overlap_seconds"] == 4.0
    assert match["event_coverage"] == 0.5
    assert match["annotation_coverage"] == 1.0
    assert payload["match_mode"] == "any"
    assert payload["min_annotation_coverage"] == 0.0
    assert payload["min_event_coverage"] == 0.0
    assert "overlap" in payload["rule"]

    window = payload["window_comparison"]
    assert window["available"] is True
    assert window["threshold"] == 0.5
    assert window["window_overlap_fraction"] == 0.5
    assert window["total_windows"] == 7
    assert window["expert_positive_windows"] == 5
    assert window["predicted_positive_windows"] == 7
    assert window["true_positive"] == 5
    assert window["false_positive"] == 2
    assert window["false_negative"] == 0
    assert window["true_negative"] == 0
    assert window["sensitivity"] == 1.0
    assert window["precision"] == pytest.approx(5 / 7, abs=1e-5)
    assert window["specificity"] == 0.0
    assert window["f1"] == pytest.approx(10 / 12, abs=1e-5)
    assert window["accuracy"] == pytest.approx(5 / 7, abs=1e-5)
    assert "50%" in window["rule"]

    full_window = client.get(
        f"{ANALYSES_API}/{analysis_id}/comparison",
        params={"window_overlap_fraction": 1.0},
    ).json()["window_comparison"]
    assert full_window["expert_positive_windows"] == 3
    assert full_window["true_positive"] == 3
    assert full_window["false_positive"] == 4
    assert full_window["false_negative"] == 0
    assert full_window["precision"] == pytest.approx(3 / 7, abs=1e-5)
    assert "100%" in full_window["rule"]

    # A stricter event rule turns the single match into one missed annotation
    # and one extra AI event. Window comparison does not change.
    strict = client.get(
        f"{ANALYSES_API}/{analysis_id}/comparison",
        params={"min_event_coverage": 0.75},
    ).json()
    assert strict["matches"] == []
    assert len(strict["missed_annotations"]) == 1
    assert strict["missed_annotations"][0]["description"] == "Seizure"
    assert len(strict["extra_events"]) == 1
    assert strict["extra_events"][0]["start_time"] == 0.0
    assert strict["summary"]["matched_annotations"] == 0
    assert strict["summary"]["missed_annotations"] == 1
    assert strict["summary"]["extra_events"] == 1
    assert "75% of the event" in strict["rule"]
    assert strict["window_comparison"]["true_positive"] == 5

    one_to_one = client.get(
        f"{ANALYSES_API}/{analysis_id}/comparison",
        params={"match_mode": "one_to_one", "min_annotation_coverage": 1.0},
    ).json()
    assert one_to_one["match_mode"] == "one_to_one"
    assert one_to_one["summary"]["matched_events"] == 1
    assert "one-to-one" in one_to_one["rule"].lower()

    assert (
        client.get(
            f"{ANALYSES_API}/{analysis_id}/comparison",
            params={"match_mode": "bad"},
        ).status_code
        == 422
    )
    assert (
        client.get(
            f"{ANALYSES_API}/{analysis_id}/comparison",
            params={"min_annotation_coverage": 1.1},
        ).status_code
        == 422
    )
    assert (
        client.get(
            f"{ANALYSES_API}/{analysis_id}/comparison",
            params={"window_overlap_fraction": -0.1},
        ).status_code
        == 422
    )

    # An old analysis without stored window scores reports why it cannot be
    # compared at window level, without inventing values.
    with SessionLocal() as session:
        for row in session.scalars(
            select(WindowScore).where(WindowScore.analysis_id == analysis_id)
        ).all():
            session.delete(row)
        session.commit()
    missing_windows = client.get(
        f"{ANALYSES_API}/{analysis_id}/comparison"
    ).json()["window_comparison"]
    assert missing_windows["available"] is False
    assert missing_windows["total_windows"] == 0
    assert missing_windows["sensitivity"] is None
    assert "no stored window scores" in missing_windows["note"]
