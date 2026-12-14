"""Tests for the labelled PhysioNet eegmat rest/task EDF files."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from app.datasets import eegmat_labelled as labelled
from app.datasets.errors import ChecksumError, DatasetError

LABELLED_DIR = Path(__file__).resolve().parents[1] / "data" / "eegmat" / "labelled"


def _fake_source(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    lines = []
    for name in ("Subject00_1.edf", "Subject00_2.edf"):
        body = f"0fake {name}".encode()
        (root / name).write_bytes(body)
        lines.append(f"{hashlib.sha256(body).hexdigest()} {name}")
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    return root


def test_file_names_and_labels() -> None:
    assert labelled.labelled_file(0, 1) == "Subject00_1.edf"
    assert labelled.labelled_file(35, 2) == "Subject35_2.edf"
    assert labelled.label_of(1) == "rest"
    assert labelled.label_of(2) == "task"
    with pytest.raises(DatasetError):
        labelled.labelled_file(36, 1)
    with pytest.raises(DatasetError):
        labelled.label_of(3)


def test_download_verifies_and_records_labels(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source")
    target = tmp_path / "target"

    manifest = labelled.download_labelled(
        target, subjects=[0], base_url=source.as_uri(), progress=None
    )

    assert manifest["file_count"] == 2
    assert manifest["license"].startswith("Open Data Commons")
    labels = {entry["file"]: entry["label"] for entry in manifest["files"]}
    assert labels == {"Subject00_1.edf": "rest", "Subject00_2.edf": "task"}
    assert labelled.verify_manifest(target) == {
        "checked": 2,
        "ok": 2,
        "failed": [],
        "missing": [],
    }


def test_bad_checksum_keeps_no_file(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source")
    (source / "Subject00_1.edf").write_bytes(b"tampered")
    target = tmp_path / "target"

    with pytest.raises(ChecksumError):
        labelled.download_labelled(
            target, subjects=[0], base_url=source.as_uri(), progress=None
        )

    assert not (target / "Subject00_1.edf").exists()
    assert list(target.rglob("*.part")) == []


def test_manifest_detects_change_and_missing(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source")
    target = tmp_path / "target"
    labelled.download_labelled(target, subjects=[0], base_url=source.as_uri(), progress=None)

    (target / "Subject00_1.edf").write_bytes(b"changed")
    (target / "Subject00_2.edf").unlink()

    report = labelled.verify_manifest(target)
    assert report["checked"] == 1
    assert [item["file"] for item in report["failed"]] == ["Subject00_1.edf"]
    assert report["missing"] == ["Subject00_2.edf"]


def test_real_labelled_recordings_load() -> None:
    if not (LABELLED_DIR / "Subject00_2.edf").is_file():
        pytest.skip(f"labelled eegmat files not present: {LABELLED_DIR}")

    rest = labelled.load_labelled(LABELLED_DIR, 0, 1)
    task = labelled.load_labelled(LABELLED_DIR, 0, 2)

    from app.datasets.eegmat import CHANNELS

    assert rest.label == "rest" and task.label == "task"
    assert rest.channels == task.channels == list(CHANNELS)
    assert rest.data.shape == (19, 91000)
    assert task.data.shape == (19, 31000)
    assert rest.sampling_rate == 500.0
    assert rest.data.shape[1] > task.data.shape[1]

    report = labelled.verify_manifest(LABELLED_DIR)
    assert report["checked"] == 72
    assert report["ok"] == 72
    assert report["failed"] == []
    assert report["missing"] == []
