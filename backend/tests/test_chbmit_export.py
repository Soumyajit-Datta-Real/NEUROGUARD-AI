"""Tests for the CHB-MIT seizure feature export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.datasets.errors import DatasetError
from app.ml import chbmit_export as export

DATASET_DIR = Path(__file__).resolve().parents[1] / "data" / "chbmit"
REAL_RECORD = DATASET_DIR / "chb02" / "chb02_16.edf"


def test_export_config_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        export.SeizureExportConfig(window_seconds=0.0)
    with pytest.raises(ValueError):
        export.SeizureExportConfig(window_seconds=2.0, stride_seconds=3.0)
    with pytest.raises(ValueError):
        export.SeizureExportConfig(low_cut=10.0, high_cut=5.0)
    with pytest.raises(ValueError):
        export.SeizureExportConfig(notch_freq=0.0)


def test_export_needs_a_case_or_record(tmp_path: Path) -> None:
    with pytest.raises(DatasetError):
        export.export_cases(tmp_path, tmp_path / "out", progress=None)


def test_export_requires_a_downloaded_record(tmp_path: Path) -> None:
    with pytest.raises(DatasetError):
        export.export_cases(
            tmp_path,
            tmp_path / "out",
            records=["chb01/chb01_03.edf"],
            progress=None,
        )


def test_real_chb02_export_writes_seizure_features(tmp_path: Path) -> None:
    if not REAL_RECORD.is_file():
        pytest.skip(f"real CHB-MIT file not present: {REAL_RECORD}")

    results = export.export_cases(
        DATASET_DIR,
        tmp_path,
        records=["chb02/chb02_16.edf"],
        progress=None,
    )

    meta = results["chb02"]
    assert meta["dataset"] == "chbmit"
    assert meta["epochs"] == 897
    assert meta["label_counts"] == {"background": 815, "seizure": 82}
    assert meta["labels"] == ["background", "seizure"]
    assert meta["channels"] and len(meta["channels"]) == 23
    assert meta["sampling_rate"] == 256.0
    assert meta["config"]["window_seconds"] == 2.0
    assert meta["config"]["stride_seconds"] == 1.0
    assert meta["config"]["guard_seconds"] == 30.0
    assert meta["config"]["notch_freq"] == 60.0
    assert meta["records"][0]["path"] == "chb02/chb02_16.edf"
    assert meta["records"][0]["seizures"] == [[130.0, 212.0]]

    folder = tmp_path / "chb02"
    archive = np.load(folder / "features.npz")
    assert archive["X"].shape == (897, 23, 5)
    assert archive["X"].dtype == np.float32
    assert np.isfinite(archive["X"]).all()
    assert (archive["X"] >= 0).all()
    assert archive["y"].tolist().count("seizure") == 82
    assert set(archive["y"].tolist()) == {"background", "seizure"}
    assert set(archive["groups"].tolist()) == {"chb02/chb02_16.edf"}
    assert set(archive["subjects"].tolist()) == {"chb02"}
    assert archive["onsets"].shape == (897,)
    assert 129.0 in archive["onsets"].tolist()
    assert archive["bands"].tolist() == list(export.BAND_ORDER)
    assert archive["channels"].tolist() == meta["channels"]

    assert json.loads((folder / "meta.json").read_text()) == meta
    split = json.loads((folder / "split.json").read_text())
    assert split["cases"]["train"] == ["chb02"]
    assert split["cases"]["validation"] == []
    assert split["cases"]["test"] == []


def test_real_chb02_export_rejects_a_record_of_another_case(tmp_path: Path) -> None:
    if not REAL_RECORD.is_file():
        pytest.skip(f"real CHB-MIT file not present: {REAL_RECORD}")

    with pytest.raises(DatasetError):
        export.export_case(
            DATASET_DIR,
            tmp_path,
            "chb02",
            records=["chb01/chb01_03.edf"],
            progress=None,
        )
