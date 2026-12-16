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


def test_average_precision_known_values() -> None:
    # Ranked labels P, N, N, P: precision 1 at recall 0.5 and precision 0.5
    # at recall 1.0 -> AP = 0.5 * 1.0 + 0.5 * 0.5 = 0.75.
    assert metrics.average_precision_binary([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6]) == pytest.approx(
        0.75
    )
    assert metrics.average_precision_binary([0, 1], [0.2, 0.8]) == pytest.approx(1.0)
    # Tied scores are one threshold: one positive and one negative -> 0.5.
    assert metrics.average_precision_binary([0, 1], [0.5, 0.5]) == pytest.approx(0.5)


def test_curves_have_expected_points_and_can_be_downsampled() -> None:
    truth = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.35, 0.8]
    roc = metrics.roc_curve_binary(truth, scores, max_points=200)
    assert roc["fpr"][0] == 0.0 and roc["tpr"][0] == 0.0
    assert roc["fpr"][-1] == 1.0 and roc["tpr"][-1] == 1.0
    assert roc["thresholds"][0] is None
    assert all(0.0 <= value <= 1.0 for value in roc["fpr"] + roc["tpr"])

    pr = metrics.precision_recall_curve_binary(truth, scores, max_points=200)
    assert pr["recall"][0] == 0.0 and pr["precision"][0] == 1.0
    assert pr["recall"][-1] == 1.0
    assert pr["precision"][-1] == pytest.approx(0.5)
    small = metrics.roc_curve_binary(truth, scores, max_points=3)
    assert len(small["fpr"]) <= 3


def test_binary_threshold_summary_counts() -> None:
    report = metrics.binary_threshold_summary([0, 0, 1, 1], [0.1, 0.4, 0.7, 0.2], 0.5)
    assert report["true_positive"] == 1
    assert report["false_positive"] == 0
    assert report["false_negative"] == 1
    assert report["true_negative"] == 2
    assert report["sensitivity"] == 0.5
    assert report["precision"] == 1.0
    assert report["specificity"] == 1.0
    assert report["accuracy"] == 0.75
    assert report["balanced_accuracy"] == 0.75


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
