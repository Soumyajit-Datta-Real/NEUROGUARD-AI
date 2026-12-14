"""Tests for the Kaggle mental-arithmetic EEG dataset (eegmat CSV copy)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.datasets import eegmat
from app.datasets.errors import ChecksumError, DatasetError

# Real files are not committed. Tests that need them skip when absent.
DATASET_DIR = Path(__file__).resolve().parents[1] / "data" / "eegmat"


def _fake_source(
    root: Path, *, subjects: int = 36, rows: int = 3, columns: int = 19
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    body = "\n".join(
        ",".join(str((row + column) % 7) for column in range(columns))
        for row in range(rows)
    )
    for index in range(subjects):
        (root / f"s{index:02d}.csv").write_text(body + "\n")
    return root


def test_import_writes_a_manifest_without_labels(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source")
    target = tmp_path / "target"

    manifest = eegmat.import_dataset(source, target, progress=None)

    assert manifest["file_count"] == 36
    assert manifest["sampling_rate"] == 500.0
    assert manifest["channels"] == list(eegmat.CHANNELS)
    assert manifest["source_slug"] == eegmat.KAGGLE_SLUG
    assert "no label column" in manifest["label_note"]
    entry = manifest["files"][0]
    assert entry["file"] == "s00.csv"
    assert entry["labels"] == "none"
    assert entry["row_count"] == 3
    assert entry["verified"] is True
    assert (target / "s35.csv").is_file()
    assert json.loads((target / eegmat.MANIFEST_FILE).read_text()) == manifest


def test_load_subject_uses_the_documented_channel_order(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source")
    target = tmp_path / "target"
    eegmat.import_dataset(source, target, progress=None)

    subject = eegmat.load_subject(target, 5)

    assert subject.subject == "s05"
    assert subject.channels == list(eegmat.CHANNELS)
    assert subject.data.shape == (19, 3)
    assert subject.data.dtype == np.float32
    assert subject.sampling_rate == 500.0
    assert subject.sample_count == 3


def test_subject_index_is_checked(tmp_path: Path) -> None:
    with pytest.raises(DatasetError):
        eegmat.subject_file(-1)
    with pytest.raises(DatasetError):
        eegmat.subject_file(eegmat.SUBJECT_COUNT)
    with pytest.raises(DatasetError):
        eegmat.load_subject(tmp_path, eegmat.SUBJECT_COUNT)


def test_partial_source_is_rejected(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source", subjects=2)
    with pytest.raises(DatasetError, match="found 2"):
        eegmat.import_dataset(source, tmp_path / "target", progress=None)


def test_changed_file_fails_the_checksum_before_loading(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source")
    target = tmp_path / "target"
    eegmat.import_dataset(source, target, progress=None)

    (target / "s00.csv").write_text("1,2,3\n")
    with pytest.raises(ChecksumError):
        eegmat.load_subject(target, 0)


def test_verify_manifest_reports_changed_and_missing(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source")
    target = tmp_path / "target"
    eegmat.import_dataset(source, target, progress=None)

    (target / "s00.csv").write_text("changed\n")
    (target / "s01.csv").unlink()

    report = eegmat.verify_manifest(target)
    assert report["checked"] == 35
    assert report["ok"] == 34
    assert [item["file"] for item in report["failed"]] == ["s00.csv"]
    assert report["missing"] == ["s01.csv"]


def test_real_dataset_loads_and_verifies() -> None:
    if not (DATASET_DIR / "s00.csv").is_file():
        pytest.skip(f"real dataset not present: {DATASET_DIR}")

    subject = eegmat.load_subject(DATASET_DIR, 0)
    assert subject.channels == list(eegmat.CHANNELS)
    assert subject.sample_count > 30000
    assert subject.duration_seconds > 60
    assert np.isfinite(subject.data).all()

    report = eegmat.verify_manifest(DATASET_DIR)
    assert report["checked"] == eegmat.SUBJECT_COUNT
    assert report["ok"] == eegmat.SUBJECT_COUNT
    assert report["failed"] == []
    assert report["missing"] == []
