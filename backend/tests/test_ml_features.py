"""Tests for epoching, band-power features, splits and feature export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.ml import export, features
from app.ml.split import subject_split

EEGMMIDB_DIR = Path(__file__).resolve().parents[1] / "data" / "eegmmidb"
EEGMAT_DIR = Path(__file__).resolve().parents[1] / "data" / "eegmat" / "labelled"


def _sine_data(seconds: float = 3.0, sfreq: float = 160.0) -> np.ndarray:
    time = np.arange(int(seconds * sfreq)) / sfreq
    signal = 50.0 * np.sin(2 * np.pi * 10 * time) + 5.0 * np.sin(2 * np.pi * 2 * time)
    return np.vstack([signal, signal * 0.5]).astype(np.float32)


def test_band_power_peaks_in_the_sine_band() -> None:
    powers = features.band_power_matrix(_sine_data(), 160.0)

    assert powers.shape == (2, len(features.BAND_ORDER))
    alpha = features.BAND_ORDER.index("alpha")
    delta = features.BAND_ORDER.index("delta")
    assert int(np.argmax(powers[0])) == alpha
    assert powers[0, alpha] > 10 * powers[0, delta]


def test_epochs_are_cut_and_outside_epochs_are_counted() -> None:
    config = features.EpochConfig(
        epoch_seconds=1.0, offset_seconds=0.0, ptp_limit_uv=1000.0
    )
    batch = features.extract_features(_sine_data(), 160.0, [0.0, 1.0, 2.9], config)

    assert batch.features.shape == (2, 2, len(features.BAND_ORDER))
    assert batch.rejected == 1
    assert batch.reasons["outside_recording"] == 1
    assert batch.indices.tolist() == [0, 1]


def test_large_amplitude_rejects_the_epoch() -> None:
    data = _sine_data()
    data[0, 170] = 500.0
    config = features.EpochConfig(
        epoch_seconds=1.0, offset_seconds=0.0, ptp_limit_uv=150.0
    )

    batch = features.extract_features(data, 160.0, [0.0, 1.0], config)

    assert batch.rejected >= 1
    assert batch.reasons["amplitude"] >= 1
    assert batch.features.shape[0] + batch.rejected == 2


def test_window_onsets_respect_the_overlap() -> None:
    onsets = features.window_onsets(60.0, 3.0, 0.5)
    assert len(onsets) == 39
    assert onsets[0] == 0.0
    assert onsets[1] == 1.5
    assert onsets[-1] == 57.0

    with pytest.raises(ValueError):
        features.window_onsets(60.0, 3.0, 1.0)


def test_subject_split_has_no_overlap_and_is_repeatable() -> None:
    subjects = [f"S{index:03d}" for index in range(1, 110)]
    split = subject_split(subjects)

    train, validation, test = set(split["train"]), set(split["validation"]), set(split["test"])
    assert not train & validation and not train & test and not validation & test
    assert len(train) + len(validation) + len(test) == 109
    assert len(train) == 87 and len(validation) == 11 and len(test) == 11
    assert subject_split(subjects) == split


def test_eegmmidb_export_writes_features_and_meta(tmp_path: Path) -> None:
    if not (EEGMMIDB_DIR / "S001" / "S001R04.edf").is_file():
        pytest.skip(f"EEGMMIDB files not present: {EEGMMIDB_DIR}")

    output = tmp_path / "features"
    meta = export.build_eegmmidb(
        EEGMMIDB_DIR, output, subjects=(1,), runs=(4, 6), progress=None
    )

    archive = np.load(output / "features.npz")
    assert meta["epochs"] > 0
    assert archive["X"].shape == (meta["epochs"], 64, len(features.BAND_ORDER))
    assert archive["X"].dtype == np.float32
    assert set(archive["y"]) <= {
        "left_fist",
        "right_fist",
        "both_fists",
        "both_feet",
    }
    assert set(archive["subjects"]) == {"S001"}
    assert set(archive["groups"].tolist()) == {4, 6}
    assert meta["channels"] and len(meta["channels"]) == 64
    split = json.loads((output / "split.json").read_text())
    # The split covers only the exported subjects.
    assert sorted(split["train"] + split["validation"] + split["test"]) == ["S001"]
    assert json.loads((output / "meta.json").read_text()) == meta


def test_eegmmidb_export_saves_raw_epochs(tmp_path: Path) -> None:
    if not (EEGMMIDB_DIR / "S001" / "S001R04.edf").is_file():
        pytest.skip(f"EEGMMIDB files not present: {EEGMMIDB_DIR}")

    output = tmp_path / "features"
    meta = export.build_eegmmidb(
        EEGMMIDB_DIR, output, subjects=(1,), runs=(4,), save_raw=True, progress=None
    )

    archive = np.load(output / "raw_epochs.npz")
    assert archive["raw"].shape == (meta["epochs"], 64, 480)
    assert archive["raw"].dtype == np.float16
    assert meta["raw_epochs"] is True
    assert meta["sampling_rate"] == pytest.approx(160.0)


def test_eegmat_export_writes_labelled_epochs(tmp_path: Path) -> None:
    if not (EEGMAT_DIR / "Subject00_2.edf").is_file():
        pytest.skip(f"Labelled eegmat files not present: {EEGMAT_DIR}")

    output = tmp_path / "features"
    meta = export.build_eegmat(EEGMAT_DIR, output, subjects=(0,), progress=None)

    archive = np.load(output / "features.npz")
    assert meta["epochs"] > 0
    assert archive["X"].shape[1:] == (19, len(features.BAND_ORDER))
    assert set(archive["y"]) == {"rest", "task"}
    assert meta["label_counts"]["rest"] > 0
    assert meta["label_counts"]["task"] > 0
    assert meta["label_rule"].startswith("segment 1 is rest")
    split = json.loads((output / "split.json").read_text())
    # One subject: it lands in the training partition, and no empty partitions
    # are invented for subjects that are not in the file.
    assert split["train"] == ["Subject00"]
    assert split["validation"] == [] and split["test"] == []
