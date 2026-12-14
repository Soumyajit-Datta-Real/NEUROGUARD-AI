"""Tests for the NumPy metrics."""

from __future__ import annotations

import numpy as np
import pytest

from app.ml import metrics


def test_accuracy_and_confusion_matrix() -> None:
    truth = [0, 0, 1, 1]
    predicted = [0, 1, 0, 1]

    assert metrics.accuracy(truth, predicted) == 0.5
    matrix, names = metrics.confusion_matrix(truth, predicted)
    assert names == [0, 1]
    assert matrix.tolist() == [[1, 1], [1, 1]]
    assert metrics.balanced_accuracy(truth, predicted) == 0.5


def test_imbalanced_case_has_hand_checked_values() -> None:
    truth = [0, 0, 0, 1]
    predicted = [0, 0, 0, 0]

    assert metrics.accuracy(truth, predicted) == pytest.approx(0.75)
    assert metrics.balanced_accuracy(truth, predicted) == pytest.approx(0.5)

    report = metrics.precision_recall_f1(truth, predicted)
    # One class-1 sample is predicted as class 0, so class 0 precision is 3/4.
    assert report["per_class"]["0"] == {
        "precision": 0.75,
        "recall": 1.0,
        "f1": pytest.approx(6.0 / 7.0),
        "support": 3,
    }
    assert report["per_class"]["1"]["f1"] == 0.0
    assert report["macro_f1"] == pytest.approx(3.0 / 7.0)
    assert report["weighted_f1"] == pytest.approx(4.5 / 7.0)


def test_roc_auc_known_values() -> None:
    # Three of four positive/negative pairs are ordered correctly.
    assert metrics.roc_auc_binary([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    # Equal scores count as one half.
    assert metrics.roc_auc_binary([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    assert metrics.roc_auc_binary([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)


def test_roc_auc_needs_both_classes() -> None:
    with pytest.raises(ValueError, match="both classes"):
        metrics.roc_auc_binary([1, 1], [0.2, 0.3])
    with pytest.raises(ValueError, match="0 and 1"):
        metrics.roc_auc_binary([0, 2], [0.2, 0.3])


def test_one_vs_rest_auc_is_one_for_perfect_scores() -> None:
    names = ["alpha", "beta", "gamma"]
    scores = np.eye(3)
    assert metrics.roc_auc_ovr(names, scores, names) == pytest.approx(1.0)


def test_bootstrap_interval_brackets_the_point() -> None:
    perfect_low, perfect_high = metrics.bootstrap_ci(
        metrics.accuracy, [0, 1, 0, 1], [0, 1, 0, 1], n_boot=100
    )
    assert (perfect_low, perfect_high) == (1.0, 1.0)

    low, high = metrics.bootstrap_ci(
        metrics.accuracy, [0, 1, 0, 1], [0, 0, 1, 1], n_boot=200
    )
    assert 0.0 <= low <= 0.5 <= high <= 1.0


def test_summary_holds_every_metric() -> None:
    scores = np.asarray(
        [[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]], dtype=float
    )
    report = metrics.summary([0, 0, 1, 1], [0, 1, 0, 1], scores=scores, labels=[0, 1])

    assert report["samples"] == 4
    assert report["labels"] == ["0", "1"]
    assert report["confusion_matrix"] == [[1, 1], [1, 1]]
    assert report["accuracy"] == 0.5
    assert report["accuracy_ci95"][0] <= 0.5 <= report["accuracy_ci95"][1]
    assert report["auc_macro_ovr"] > 0.5
    assert len(report["per_class"]) == 2


def test_empty_input_is_rejected() -> None:
    with pytest.raises(ValueError):
        metrics.accuracy([], [])
    with pytest.raises(ValueError):
        metrics.confusion_matrix([0], [0, 1])
