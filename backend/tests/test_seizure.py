"""Tests for the CHB-MIT seizure model and event-level evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.ml import seizure
from app.ml.features import BAND_ORDER


def test_smoothing_uses_edge_padding_and_known_values() -> None:
    onsets = [0.0, 1.0, 2.0, 3.0, 4.0]
    probs = [0.0, 0.0, 1.0, 0.0, 0.0]

    smoothed = seizure.smooth_probabilities(onsets, probs, 3, stride_seconds=1.0)

    assert np.allclose(smoothed, [0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0])


def test_smoothing_does_not_cross_a_guard_gap() -> None:
    onsets = [0.0, 1.0, 2.0, 100.0, 101.0, 102.0]
    probs = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    smoothed = seizure.smooth_probabilities(onsets, probs, 3, stride_seconds=1.0)

    # The runs are smoothed separately, so the gap stays clean.
    assert smoothed[2] == pytest.approx(0.0)
    assert smoothed[3] == pytest.approx(0.0)
    assert smoothed[0] == pytest.approx(2.0 / 3.0)
    assert smoothed[5] == pytest.approx(2.0 / 3.0)


def test_positive_windows_merge_and_short_events_are_dropped() -> None:
    config = seizure.EventConfig(
        smooth_windows=1, min_event_seconds=4.0, merge_gap_seconds=1.0
    )
    onsets = [float(value) for value in range(10)]
    smoothed = [0.0, 0.0, 0.9, 0.9, 0.9, 0.0, 0.0, 0.0, 0.9, 0.0]

    events = seizure.merge_positive_events(onsets, smoothed, 0.5, 2.0, config)

    # The run at 2, 3, 4 gives [2, 6) and is kept; the single window at 8 gives
    # [8, 10), which is shorter than 4 s and is dropped.
    assert events == [(2.0, 6.0)]

    # A gap of one window is bridged when merge_gap_seconds allows it.
    bridging = seizure.EventConfig(
        smooth_windows=1, min_event_seconds=4.0, merge_gap_seconds=1.0
    )
    assert seizure.merge_positive_events(
        [0.0, 1.0, 2.0, 3.0], [1.0, 1.0, 0.0, 1.0], 0.5, 2.0, bridging
    ) == [(0.0, 5.0)]


def test_event_config_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        seizure.EventConfig(smooth_windows=0)
    with pytest.raises(ValueError):
        seizure.EventConfig(min_event_seconds=0.0)
    with pytest.raises(ValueError):
        seizure.EventConfig(merge_gap_seconds=-1.0)


def _event_corpus() -> seizure.Corpus:
    onsets = np.arange(60, dtype=np.float64)  # 60 windows, 2 s each, 1 s stride
    groups = np.asarray(["chb02/chb02_16.edf"] * len(onsets))
    subjects = np.asarray(["chb02"] * len(onsets))
    labels = np.where((onsets + 1.0 >= 20.0) & (onsets + 1.0 < 30.0), "seizure", "background")
    return seizure.Corpus(
        X=np.zeros((len(onsets), 4, len(BAND_ORDER)), dtype=np.float32),
        y=labels,
        subjects=subjects,
        groups=groups,
        onsets=onsets,
        channels=["FP1-F7", "F7-T7", "T7-P7", "P7-O1"],
        bands=list(BAND_ORDER),
        sampling_rate=256.0,
        window_seconds=2.0,
        stride_seconds=1.0,
        records={
            "chb02/chb02_16.edf": {
                "case": "chb02",
                "duration_seconds": 60.0,
                "seizures": [(20.0, 30.0)],
            }
        },
        cases=["chb02"],
    )


def test_event_report_counts_one_detection_and_one_false_alarm() -> None:
    corpus = _event_corpus()
    probabilities = np.zeros(len(corpus.onsets), dtype=np.float64)
    probabilities[18:30] = 1.0  # event [18, 31), overlaps the seizure [20, 30)
    probabilities[45:48] = 1.0  # event [45, 49), a false alarm of 4 s
    config = seizure.EventConfig(
        smooth_windows=1, min_event_seconds=4.0, merge_gap_seconds=1.0
    )

    report = seizure.event_report(
        corpus, probabilities, 0.5, ["chb02"], config
    )

    assert report["records"] == 1
    assert report["patients"] == 1
    assert report["hours"] == pytest.approx(60.0 / 3600.0, abs=1e-4)
    assert report["seizures"] == 1
    assert report["detected"] == 1
    assert report["sensitivity"] == pytest.approx(1.0)
    assert report["predicted_events"] == 2
    assert report["false_alarms"] == 1
    assert report["false_alarms_per_hour"] == pytest.approx(60.0)
    assert report["detection_delay_seconds"]["median"] == pytest.approx(-2.0)
    assert report["matches"][0]["event"] == [18.0, 31.0]
    assert report["false_alarm_events"] == [
        {"record": "chb02/chb02_16.edf", "start": 45.0, "stop": 49.0}
    ]
    patient = report["per_patient"]["chb02"]
    assert patient["seizures"] == 1 and patient["detected"] == 1
    assert patient["false_alarms_per_hour"] == pytest.approx(60.0)
    assert report["windows"] == 60


def test_event_report_marks_a_missed_seizure() -> None:
    corpus = _event_corpus()
    probabilities = np.zeros(len(corpus.onsets), dtype=np.float64)
    config = seizure.EventConfig(smooth_windows=1)

    report = seizure.event_report(corpus, probabilities, 0.5, ["chb02"], config)

    assert report["seizures"] == 1
    assert report["detected"] == 0
    assert report["sensitivity"] == pytest.approx(0.0)
    assert report["false_alarms"] == 0
    assert report["detection_delay_seconds"] is None
    assert report["matches"][0]["detected"] is False


def _write_synthetic_root(root: Path, cases: int = 10) -> list[str]:
    """Ten tiny cases with one 120 s record and one 10 s seizure each."""
    rng = np.random.default_rng(0)
    names = [f"chb{index:02d}" for index in range(1, cases + 1)]
    bands = list(BAND_ORDER)
    channels = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1"]
    for case in names:
        folder = root / case
        folder.mkdir(parents=True, exist_ok=True)
        onsets = np.arange(118, dtype=np.float64)
        labels = np.where(
            (onsets + 1.0 >= 40.0) & (onsets + 1.0 < 50.0), "seizure", "background"
        )
        X = rng.normal(1.0, 0.2, size=(len(onsets), 4, 5)).astype(np.float32)
        seizure_mask = labels == "seizure"
        X[seizure_mask, 0, 2] += 10.0
        X[seizure_mask, 1, 3] += 10.0
        rel_path = f"{case}/{case}_01.edf"
        np.savez_compressed(
            folder / "features.npz",
            X=X,
            y=labels,
            subjects=np.asarray([case] * len(onsets)),
            groups=np.asarray([rel_path] * len(onsets)),
            onsets=onsets,
            channels=np.asarray(channels),
            bands=np.asarray(bands),
        )
        meta = {
            "dataset": "chbmit",
            "case": case,
            "config": {
                "window_seconds": 2.0,
                "stride_seconds": 1.0,
                "guard_seconds": 30.0,
            },
            "bands": bands,
            "channels": channels,
            "sampling_rate": 256.0,
            "records": [
                {
                    "path": rel_path,
                    "duration_seconds": 120.0,
                    "seizures": [[40.0, 50.0]],
                    "windows": {"background": 108, "seizure": 10},
                }
            ],
        }
        (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return names


def test_load_corpus_aligns_channels_to_the_common_set(tmp_path: Path) -> None:
    root = tmp_path / "features"
    for case, channels in (
        ("chb01", ["A-B", "B-C", "C-D"]),
        ("chb02", ["B-C", "C-D", "D-E"]),
    ):
        folder = root / case
        folder.mkdir(parents=True)
        X = np.zeros((3, len(channels), 5), dtype=np.float32)
        for index in range(len(channels)):
            X[:, index, :] = float(index + 1)
        rel_path = f"{case}/{case}_01.edf"
        np.savez_compressed(
            folder / "features.npz",
            X=X,
            y=np.asarray(["background", "seizure", "background"]),
            subjects=np.asarray([case] * 3),
            groups=np.asarray([rel_path] * 3),
            onsets=np.asarray([0.0, 1.0, 2.0]),
            channels=np.asarray(channels),
            bands=np.asarray(list(BAND_ORDER)),
        )
        meta = {
            "channels": channels,
            "bands": list(BAND_ORDER),
            "sampling_rate": 256.0,
            "config": {"window_seconds": 2.0, "stride_seconds": 1.0},
            "records": [{"path": rel_path, "duration_seconds": 10.0, "seizures": [[1.0, 2.0]]}],
        }
        (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    corpus = seizure.load_corpus(root)

    assert corpus.channels == ["B-C", "C-D"]
    assert corpus.X.shape == (6, 2, 5)
    # chb01 keeps channels 1 and 2 (values 2 and 3); chb02 keeps channels 0 and 1.
    assert corpus.X[0, 0, 0] == pytest.approx(2.0)
    assert corpus.X[0, 1, 0] == pytest.approx(3.0)
    assert corpus.X[3, 0, 0] == pytest.approx(1.0)
    assert corpus.X[3, 1, 0] == pytest.approx(2.0)


def test_load_corpus_and_seed_study_on_synthetic_cases(tmp_path: Path) -> None:
    features = tmp_path / "features"
    names = _write_synthetic_root(features, cases=10)

    corpus = seizure.load_corpus(features)
    assert corpus.cases == names
    assert corpus.X.shape == (10 * 118, 4, 5)
    assert corpus.window_seconds == 2.0 and corpus.stride_seconds == 1.0
    assert len(corpus.records) == 10
    with pytest.raises(ValueError):
        seizure.load_corpus(features, cases=["chb11"])

    config = seizure.SeizureModelConfig(epochs=40, batch_size=64, patience=40)
    output = tmp_path / "models"
    summary_payload = seizure.run_seed_study(
        features, output, seeds=(1, 2), config=config, progress=None
    )

    assert summary_payload["seeds"] == [1, 2]
    assert len(summary_payload["runs"]) == 2
    assert summary_payload["test_sensitivity"]["mean"] == pytest.approx(1.0)
    assert summary_payload["test_false_alarms_per_hour"]["mean"] >= 0.0
    assert summary_payload["test_detection_delay_median_seconds"] is not None
    assert (output / "summary.json").is_file()

    metrics = json.loads((output / "seed-1" / "metrics.json").read_text())
    assert metrics["split"]["counts"] == {"train": 6, "validation": 2, "test": 2}
    assert metrics["test"]["seizures"] == 2
    assert metrics["test"]["detected"] == 2
    assert metrics["threshold_rule"].startswith("chosen on validation patients")

    model, checkpoint = seizure.load_checkpoint(output / "seed-1" / "model.pt")
    assert checkpoint["threshold"] == pytest.approx(metrics["threshold"])
    assert checkpoint["labels"] == ["background", "seizure"]
    # The reloaded model scores windows through the same scaling path.
    from app.ml import baseline
    import torch

    matrix = baseline.prepare_matrix(corpus.X, log_power=True)
    scaled = baseline.apply_scaler(
        matrix, checkpoint["feature_mean"], checkpoint["feature_std"]
    )
    with torch.no_grad():
        reloaded = model(torch.from_numpy(scaled[:5])).argmax(dim=1).numpy()
    assert reloaded.shape == (5,)
