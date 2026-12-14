"""Tests for the PyTorch logistic-regression baseline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.ml import baseline, metrics
from app.ml.baseline import BaselineConfig


def _synthetic(
    *, subjects: int = 6, per_subject: int = 60, classes: int = 2, seed: int = 0
) -> tuple[np.ndarray, list[str], list[str]]:
    rng = np.random.default_rng(seed)
    features: list[np.ndarray] = []
    targets: list[str] = []
    subject_ids: list[str] = []
    for subject in range(subjects):
        for index in range(per_subject):
            label = index % classes
            block = np.zeros((2, 5), dtype=np.float32)
            block[label % 2, 2] = 25.0 + subject
            features.append(block + rng.normal(0, 1.0, (2, 5)).astype(np.float32))
            targets.append(f"class{label}")
            subject_ids.append(f"S{subject:03d}")
    return np.stack(features), targets, subject_ids


def test_baseline_learns_separable_data_and_saves_a_checkpoint(tmp_path: Path) -> None:
    features, targets, subjects = _synthetic()
    config = BaselineConfig(epochs=150, learning_rate=0.05, patience=40)

    run = baseline.train_baseline(
        features,
        targets,
        subjects,
        config=config,
        output_dir=tmp_path,
        dataset_name="synthetic",
        progress=None,
    )

    assert run["test"]["samples"] > 0
    assert run["test"]["accuracy"] >= 0.9
    assert run["test"]["balanced_accuracy"] >= 0.9
    assert run["split"]["counts"] == {"train": 4, "validation": 1, "test": 1}
    assert (tmp_path / "model.pt").is_file()
    assert json.loads((tmp_path / "metrics.json").read_text())["test"] == run["test"]
    assert json.loads((tmp_path / "split.json").read_text()) == run["split"]


def test_checkpoint_reproduces_the_reported_metrics(tmp_path: Path) -> None:
    features, targets, subjects = _synthetic(seed=3)
    run = baseline.train_baseline(
        features,
        targets,
        subjects,
        config=BaselineConfig(epochs=120, learning_rate=0.05, patience=40),
        output_dir=tmp_path,
        progress=None,
    )

    model, checkpoint = baseline.load_checkpoint(tmp_path / "model.pt")
    matrix = baseline.prepare_matrix(features, log_power=checkpoint["config"]["log_power"])
    probabilities = baseline.predict_proba(
        model, matrix, checkpoint["feature_mean"], checkpoint["feature_std"]
    )
    predicted = np.asarray(checkpoint["labels"])[probabilities.argmax(axis=1)]
    mask = np.isin(np.asarray(subjects), run["split"]["test"])

    recomputed = metrics.summary(
        np.asarray(targets)[mask], predicted[mask], labels=checkpoint["labels"]
    )
    assert recomputed["accuracy"] == pytest.approx(run["test"]["accuracy"])


def test_partition_without_epochs_is_rejected() -> None:
    features, targets, subjects = _synthetic(subjects=1, per_subject=40)

    with pytest.raises(ValueError, match="partition has no epochs"):
        baseline.train_baseline(
            features,
            targets,
            subjects,
            config=BaselineConfig(epochs=5),
            progress=None,
        )


def test_scaler_uses_the_given_rows_only() -> None:
    matrix = np.asarray([[1.0, 2.0], [3.0, 6.0]], dtype=np.float64)
    mean, std = baseline.fit_scaler(matrix)

    assert mean.tolist() == [2.0, 4.0]
    assert std.tolist() == [1.0, 2.0]
    assert baseline.apply_scaler(matrix, mean, std).tolist() == [[-1.0, -1.0], [1.0, 1.0]]
