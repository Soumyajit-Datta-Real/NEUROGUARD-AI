"""Classification metrics in NumPy.

These are small tested replacements for the scikit-learn metrics, which cannot
load on this machine because of the application control policy. Every function
checks its input and never returns a value for an undefined case.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def _arrays(y_true: Sequence[Any], y_pred: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    if truth.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    if truth.size == 0:
        raise ValueError("No samples were given.")
    return truth, predicted


def accuracy(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    truth, predicted = _arrays(y_true, y_pred)
    return float(np.mean(truth == predicted))


def _label_list(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[Any] | None) -> list[Any]:
    if labels is not None:
        if len(labels) == 0:
            raise ValueError("The label list is empty.")
        return list(labels)
    return sorted({str(value) for value in np.concatenate([y_true, y_pred])}) if y_true.dtype.kind in "US" else sorted(set(y_true.tolist()) | set(y_pred.tolist()))


def confusion_matrix(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Sequence[Any] | None = None,
) -> tuple[np.ndarray, list[Any]]:
    """Rows are true labels, columns are predicted labels."""
    truth, predicted = _arrays(y_true, y_pred)
    names = _label_list(truth, predicted, labels)
    index = {str(name): position for position, name in enumerate(names)}
    matrix = np.zeros((len(names), len(names)), dtype=np.int64)
    for true_value, predicted_value in zip(truth.tolist(), predicted.tolist(), strict=True):
        if str(true_value) not in index:
            raise ValueError(f"Label {true_value!r} is not in the label list.")
        if str(predicted_value) not in index:
            raise ValueError(f"Label {predicted_value!r} is not in the label list.")
        matrix[index[str(true_value)], index[str(predicted_value)]] += 1
    return matrix, names


def balanced_accuracy(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Sequence[Any] | None = None,
) -> float:
    matrix, names = confusion_matrix(y_true, y_pred, labels)
    recalls = []
    for position in range(len(names)):
        support = matrix[position].sum()
        if support == 0:
            continue
        recalls.append(matrix[position, position] / support)
    if not recalls:
        raise ValueError("No class has samples in y_true.")
    return float(np.mean(recalls))


def precision_recall_f1(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Sequence[Any] | None = None,
) -> dict:
    matrix, names = confusion_matrix(y_true, y_pred, labels)
    per_class: dict[str, dict[str, float | int]] = {}
    weighted_sum = 0.0
    total_support = 0

    for position, name in enumerate(names):
        true_positive = float(matrix[position, position])
        predicted_positive = float(matrix[:, position].sum())
        support = int(matrix[position].sum())
        precision = true_positive / predicted_positive if predicted_positive else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        per_class[str(name)] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": support,
        }
        weighted_sum += f1 * support
        total_support += support

    macro = float(np.mean([entry["f1"] for entry in per_class.values()]))
    return {
        "per_class": per_class,
        "macro_f1": macro,
        "weighted_f1": float(weighted_sum / total_support) if total_support else 0.0,
    }


def roc_auc_binary(y_true: Sequence[Any], scores: Sequence[float]) -> float:
    """Rank-based ROC AUC for two classes. Ties count as one half."""
    truth = np.asarray(y_true)
    values = np.asarray(scores, dtype=float)
    if truth.shape != values.shape:
        raise ValueError("y_true and scores must have the same shape.")
    if truth.size == 0:
        raise ValueError("No samples were given.")
    positive = truth == 1
    negative = truth == 0
    if not (positive | negative).all():
        raise ValueError("ROC AUC needs exactly the labels 0 and 1.")
    n_positive = int(positive.sum())
    n_negative = int(negative.sum())
    if n_positive == 0 or n_negative == 0:
        raise ValueError("ROC AUC needs both classes in y_true.")

    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        ranks[order[start : end + 1]] = (start + end) / 2.0 + 1.0
        start = end + 1

    return float(
        (ranks[positive].sum() - n_positive * (n_positive + 1) / 2.0)
        / (n_positive * n_negative)
    )


def roc_auc_ovr(
    y_true: Sequence[Any],
    scores: np.ndarray,
    labels: Sequence[Any] | None = None,
) -> float:
    """Macro one-vs-rest ROC AUC for a score matrix (samples x classes)."""
    truth = np.asarray(y_true)
    matrix = np.asarray(scores, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != truth.shape[0]:
        raise ValueError("scores must be a samples x classes matrix.")
    names = _label_list(truth, truth, labels)
    if matrix.shape[1] != len(names):
        raise ValueError("The score matrix has a different number of classes.")

    scores_per_class: list[float] = []
    for position, name in enumerate(names):
        binary = (truth == name) | (truth == str(name))
        if binary.sum() == 0 or binary.sum() == len(truth):
            continue
        scores_per_class.append(roc_auc_binary(binary.astype(int), matrix[:, position]))
    if not scores_per_class:
        raise ValueError("No class has both positive and negative samples.")
    return float(np.mean(scores_per_class))


def bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    n_boot: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap over samples. Resamples without a defined value are skipped."""
    truth, predicted = _arrays(y_true, y_pred)
    if not 0.0 < confidence < 1.0:
        raise ValueError("Confidence must be between 0 and 1.")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1.")

    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_boot):
        indices = rng.integers(0, len(truth), size=len(truth))
        try:
            values.append(float(metric(truth[indices], predicted[indices])))
        except ValueError:
            continue
    if not values:
        raise ValueError("The metric was undefined in every resample.")
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(values, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(low), float(high)


def summary(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    scores: np.ndarray | None = None,
    labels: Sequence[Any] | None = None,
) -> dict:
    """One report with every metric, plus AUC when a score matrix is given."""
    truth, predicted = _arrays(y_true, y_pred)
    matrix, names = confusion_matrix(truth, predicted, labels)
    prf = precision_recall_f1(truth, predicted, names)
    report: dict = {
        "samples": int(truth.size),
        "accuracy": accuracy(truth, predicted),
        "balanced_accuracy": balanced_accuracy(truth, predicted, names),
        "macro_f1": prf["macro_f1"],
        "weighted_f1": prf["weighted_f1"],
        "per_class": prf["per_class"],
        "labels": [str(name) for name in names],
        "confusion_matrix": matrix.tolist(),
        "accuracy_ci95": list(bootstrap_ci(accuracy, truth, predicted)),
    }
    if scores is not None:
        report["auc_macro_ovr"] = roc_auc_ovr(truth, scores, names)
    return report
