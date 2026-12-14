"""Tests for EEGNet on raw epochs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from app.ml import eegnet


def _synthetic_raw(
    *,
    subjects: int = 6,
    per_subject: int = 40,
    channels: int = 4,
    samples: int = 128,
    rate: float = 128.0,
    seed: int = 0,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Two classes: a slow and a fast sine in the first two channels."""
    rng = np.random.default_rng(seed)
    time = np.arange(samples) / rate
    raw: list[np.ndarray] = []
    targets: list[str] = []
    subject_ids: list[str] = []
    for subject in range(subjects):
        for index in range(per_subject):
            label = index % 2
            frequency = 8.0 if label == 0 else 20.0
            epoch = rng.normal(0.0, 0.5, size=(channels, samples))
            epoch[0] += 3.0 * np.sin(2 * np.pi * frequency * time)
            epoch[1] += 3.0 * np.sin(2 * np.pi * frequency * time)
            raw.append(epoch.astype(np.float32))
            targets.append("rest" if label == 0 else "task")
            subject_ids.append(f"S{subject:03d}")
    return np.stack(raw), targets, subject_ids


def test_resample_changes_the_sample_count() -> None:
    raw = np.zeros((3, 2, 100), dtype=np.float32)
    resampled = eegnet.resample_epochs(raw, 100.0, 50.0)

    assert resampled.shape == (3, 2, 50)
    assert resampled.dtype == np.float32


def test_model_forward_shape() -> None:
    model = eegnet.EEGNet(4, 128, 3)
    output = model(torch.zeros(5, 4, 128))

    assert output.shape == (5, 3)


def test_normalise_epochs_is_per_epoch_and_channel() -> None:
    raw = np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], dtype=np.float32)
    normalised = eegnet.normalise_epochs(raw)

    assert np.allclose(normalised.mean(axis=-1), 0.0, atol=1e-6)
    assert np.allclose(normalised.std(axis=-1), 1.0, atol=1e-6)


def test_training_learns_and_reload_reproduces_the_accuracy(tmp_path: Path) -> None:
    raw, targets, subjects = _synthetic_raw()
    split = {
        "train": ["S000", "S001", "S002", "S003"],
        "validation": ["S004"],
        "test": ["S005"],
    }
    config = eegnet.EEGNetConfig(
        epochs=15, batch_size=16, patience=15, target_rate=128.0
    )
    output = tmp_path / "eegnet"

    run = eegnet.train_eegnet(
        raw,
        targets,
        subjects,
        128.0,
        split=split,
        config=config,
        output_dir=output,
        dataset_name="synthetic",
        progress=None,
    )

    assert run["test"]["balanced_accuracy"] > 0.85
    saved = json.loads((output / "metrics.json").read_text())
    assert saved["dataset"] == "synthetic"
    assert saved["test"]["samples"] == 40

    model, checkpoint = eegnet.load_checkpoint(output / "model.pt")
    assert checkpoint["labels"] == ["rest", "task"]

    epochs = eegnet.normalise_epochs(
        eegnet.resample_epochs(raw, 128.0, checkpoint["target_rate"])
    )
    test_mask = np.isin(np.asarray(subjects), split["test"])
    probabilities = eegnet.predict_proba(model, epochs[test_mask])
    predicted = np.asarray(checkpoint["labels"])[probabilities.argmax(axis=1)]
    accuracy = float(
        (predicted == np.asarray(targets)[test_mask]).mean()
    )

    assert accuracy == pytest.approx(run["test"]["accuracy"], abs=1e-6)
