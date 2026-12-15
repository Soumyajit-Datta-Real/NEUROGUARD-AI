"""Tests for the multi-seed study runner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.ml import seed_study


def test_summarise_reports_mean_sample_std_and_range() -> None:
    stats = seed_study.summarise([0.70, 0.80, 0.90])

    assert stats["mean"] == pytest.approx(0.80)
    assert stats["std"] == pytest.approx(0.10)
    assert stats["min"] == pytest.approx(0.70)
    assert stats["max"] == pytest.approx(0.90)
    assert stats["values"] == [0.70, 0.80, 0.90]

    single = seed_study.summarise([0.5])
    assert single["mean"] == pytest.approx(0.5)
    assert single["std"] == 0.0


def test_parse_seeds_rejects_empty_and_repeated_values() -> None:
    assert seed_study.parse_seeds("42, 43,44") == (42, 43, 44)
    with pytest.raises(ValueError):
        seed_study.parse_seeds("")
    with pytest.raises(ValueError):
        seed_study.parse_seeds("42,42")


def _write_synthetic_features(folder: Path) -> None:
    rng = np.random.default_rng(0)
    subjects = [f"S{index:02d}" for index in range(8)]
    rows, labels, subject_ids = [], [], []
    for subject in subjects:
        for index in range(20):
            label = "rest" if index % 2 == 0 else "task"
            features = rng.normal(1.0, 0.2, size=(2, 5))
            if label == "task":
                features[0, 2] += 1.0  # alpha power differs by class
            rows.append(features.astype(np.float32))
            labels.append(label)
            subject_ids.append(subject)
    np.savez(
        folder / "features.npz",
        X=np.stack(rows),
        y=np.asarray(labels),
        subjects=np.asarray(subject_ids),
    )
    (folder / "meta.json").write_text(json.dumps({"dataset": "synthetic"}))
    (folder / "split.json").write_text(
        json.dumps(
            {
                "train": subjects[:5],
                "validation": subjects[5:6],
                "test": subjects[6:],
            }
        )
    )


def test_baseline_study_writes_per_seed_runs_and_summary(tmp_path: Path) -> None:
    features = tmp_path / "features"
    features.mkdir()
    _write_synthetic_features(features)
    output = tmp_path / "study"

    summary = seed_study.run_seed_study(
        features,
        output,
        model="baseline",
        seeds=(1, 2),
        epochs=20,
        progress=None,
    )

    assert summary["model"] == "baseline"
    assert summary["dataset"] == "synthetic"
    assert summary["seeds"] == [1, 2]
    assert len(summary["runs"]) == 2
    saved = json.loads((output / "summary.json").read_text())
    assert saved == summary

    for seed, entry in zip((1, 2), summary["runs"], strict=True):
        run_dir = output / f"seed-{seed}"
        metrics = json.loads((run_dir / "metrics.json").read_text())
        assert entry["seed"] == seed
        assert entry["test_accuracy"] == pytest.approx(metrics["test"]["accuracy"])
        assert entry["test_balanced_accuracy"] == pytest.approx(
            metrics["test"]["balanced_accuracy"]
        )

    accuracies = [entry["test_accuracy"] for entry in summary["runs"]]
    assert summary["test_accuracy"]["mean"] == pytest.approx(np.mean(accuracies))
    assert summary["test_accuracy"]["min"] == pytest.approx(min(accuracies))
    assert summary["test_accuracy"]["max"] == pytest.approx(max(accuracies))


def test_study_rejects_an_unknown_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        seed_study.run_seed_study(tmp_path, tmp_path / "out", model="other", progress=None)
