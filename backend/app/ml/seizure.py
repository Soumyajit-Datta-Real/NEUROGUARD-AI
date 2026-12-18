"""Seizure detection on CHB-MIT: training and event-level evaluation.

The model runs on window features from ``app.ml.chbmit_export`` (band powers
for a 2 s window and an 8 s context window). Two model types are supported:
logistic regression (the Step 4 baseline) and XGBoost. Both follow these rules:

- The split is patient-wise (``chbmit.patient_split``). It is fixed at split
  seed 42 for every model seed, so the spread over seeds shows training
  randomness only.
- The feature scaler uses training patients only.
- Validation patients pick the best epoch or boosting round, the temperature
  for probability calibration (temperature scaling fitted on validation
  windows by negative log-likelihood), the probability threshold and the event
  rule (smoothing width, merge gap and minimum event duration).
- Test patients are scored once with that checkpoint, temperature, threshold
  and event rule.

Event rule: window probabilities are smoothed over consecutive windows; a
window is positive when its smoothed score reaches the threshold. Consecutive
positive windows are merged into one event when their gap is at most
``merge_gap_seconds``. Events shorter than ``min_event_seconds`` are dropped.

Event metrics on the test patients:

- sensitivity: detected seizures / all seizures. A seizure is detected when a
  predicted event overlaps it.
- false alarms per hour: predicted events that overlap no seizure, divided by
  the total recording hours of the evaluated records.
- detection delay: predicted event start minus seizure start, in seconds.
  A negative delay means the event started before the labelled onset.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn

from app.datasets import chbmit
from app.datasets.errors import DatasetError
from app.ml import baseline, calibration
from app.ml import seizure_features as feature_lib
from app.ml.calibration import calibration_report
from app.ml.metrics import balanced_accuracy, summary
from app.ml.seed_study import summarise

LABELS = ("background", "seizure")
MODEL_TYPES = ("logistic", "xgboost")
MODEL_DESCRIPTIONS = {
    "logistic": "logistic regression on window band powers",
    "xgboost": "xgboost on window band powers",
}
# New checkpoints use the 2 s + context feature pipeline. These slugs keep them
# apart from older checkpoints in Model Laboratory comparison groups.
MODEL_ARCHITECTURES = {
    "logistic": "logistic_regression_context_bandpower",
    "xgboost": "xgboost_context_bandpower",
}
LEGACY_ARCHITECTURES = {
    "logistic": "logistic_regression_bandpower",
    "xgboost": "xgboost_bandpower",
}
THRESHOLD_GRID = tuple(round(0.05 + 0.025 * index, 3) for index in range(37))


@dataclass(frozen=True)
class EventConfig:
    smooth_windows: int = 3
    min_event_seconds: float = 4.0
    merge_gap_seconds: float = 1.0

    def __post_init__(self) -> None:
        if int(self.smooth_windows) != self.smooth_windows or self.smooth_windows < 1:
            raise ValueError("smooth_windows must be a positive integer.")
        if self.min_event_seconds <= 0:
            raise ValueError("min_event_seconds must be positive.")
        if self.merge_gap_seconds < 0:
            raise ValueError("merge_gap_seconds must not be negative.")


# Small tuning grid on validation patients. The first entry is the old default.
EVENT_RULE_GRID: tuple[EventConfig, ...] = tuple(
    EventConfig(
        smooth_windows=smooth,
        min_event_seconds=minimum,
        merge_gap_seconds=gap,
    )
    for smooth, gap, minimum in (
        (3, 1.0, 4.0),
        (1, 1.0, 4.0),
        (5, 1.0, 4.0),
        (3, 3.0, 4.0),
        (1, 3.0, 4.0),
        (5, 3.0, 4.0),
        (3, 1.0, 8.0),
        (1, 1.0, 8.0),
        (5, 1.0, 8.0),
        (3, 3.0, 8.0),
        (1, 3.0, 8.0),
        (5, 3.0, 8.0),
    )
)


@dataclass(frozen=True)
class SeizureModelConfig:
    epochs: int = 200
    learning_rate: float = 0.01
    weight_decay: float = 1e-3
    batch_size: int = 256
    patience: int = 30
    seed: int = 42
    split_seed: int = 42
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
    smooth_windows: int = 3
    min_event_seconds: float = 4.0
    merge_gap_seconds: float = 1.0
    model: str = "logistic"
    class_weighting: str = "none"
    temperature_scaling: bool = True
    tune_event_rule: bool = True
    xgb_max_depth: int = 4
    xgb_eta: float = 0.05
    xgb_subsample: float = 0.8
    xgb_colsample: float = 0.8
    xgb_min_child_weight: float = 2.0
    xgb_reg_lambda: float = 1.0
    num_threads: int = 8

    def __post_init__(self) -> None:
        if self.model not in MODEL_TYPES:
            raise ValueError(
                f"model must be one of {list(MODEL_TYPES)}, got '{self.model}'."
            )
        if self.class_weighting not in ("balanced", "none"):
            raise ValueError(
                "class_weighting must be 'balanced' or 'none', "
                f"got '{self.class_weighting}'."
            )
        if self.temperature_scaling and self.epochs < 1:
            raise ValueError("epochs must be at least 1.")

    def event_config(self) -> EventConfig:
        return EventConfig(
            smooth_windows=self.smooth_windows,
            min_event_seconds=self.min_event_seconds,
            merge_gap_seconds=self.merge_gap_seconds,
        )


@dataclass(frozen=True)
class Corpus:
    X: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    groups: np.ndarray
    onsets: np.ndarray
    channels: list[str]
    bands: list[str]
    sampling_rate: float
    window_seconds: float
    stride_seconds: float
    records: dict[str, dict]
    cases: list[str]
    feature_config: dict = field(default_factory=dict)
    normalisation: str = "none"
    features_per_channel: int = 5
    normalisation_stats: dict[str, tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )


def load_corpus(feature_root: Path, cases: Sequence[str] | None = None) -> Corpus:
    """Load the per-case feature files under ``feature_root`` into one corpus."""
    root = Path(feature_root)
    if not root.is_dir():
        raise ValueError(f"{root} is missing. Run app.ml.chbmit_export first.")
    available = sorted(
        folder.name
        for folder in root.iterdir()
        if folder.is_dir()
        and folder.name in chbmit.CASES
        and (folder / "features.npz").is_file()
    )
    if cases:
        wanted = sorted({chbmit.validate_case(case) for case in cases})
        missing = [case for case in wanted if case not in available]
        if missing:
            raise ValueError(
                f"No feature file for cases {missing} in {root}. "
                "Run app.ml.chbmit_export first."
            )
        selected = wanted
    else:
        selected = available
    if not selected:
        raise ValueError(f"No case feature file found in {root}.")

    loaded: list[dict] = []
    bands: list[str] | None = None
    sampling_rate = 0.0
    window_seconds = 0.0
    stride_seconds = 0.0
    context_seconds = 0.0
    normalisation = "none"
    feature_config: dict = {}
    features_per_channel = 5
    records: dict[str, dict] = {}

    for case in selected:
        folder = root / case
        meta_path = folder / "meta.json"
        if not meta_path.is_file():
            raise ValueError(f"{meta_path} is missing.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        case_bands = [str(name) for name in meta["bands"]]
        case_config = meta.get("config", {})
        case_window = float(case_config["window_seconds"])
        case_context = float(case_config.get("context_seconds", case_window))
        case_normalisation = str(case_config.get("normalisation", "none"))
        scales = 2 if case_context > case_window + 1e-9 else 1
        case_dim = len(case_bands) * scales
        case_norm_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        with np.load(folder / "features.npz", allow_pickle=False) as archive:
            case_x = np.asarray(archive["X"], dtype=np.float32)
            case_y = np.asarray(archive["y"]).astype(str)
            case_subjects = np.asarray(archive["subjects"]).astype(str)
            case_groups = np.asarray(archive["groups"]).astype(str)
            case_onsets = np.asarray(archive["onsets"], dtype=np.float64)
            if {"norm_groups", "norm_median", "norm_scale"} <= set(
                archive.files
            ):
                norm_groups = np.asarray(archive["norm_groups"]).astype(str)
                norm_median = np.asarray(archive["norm_median"], dtype=np.float64)
                norm_scale = np.asarray(archive["norm_scale"], dtype=np.float64)
                for record_id, median, scale in zip(
                    norm_groups, norm_median, norm_scale, strict=True
                ):
                    case_norm_stats[str(record_id)] = (median, scale)
        if case_x.ndim != 3 or case_x.shape[2] != case_dim:
            raise ValueError(
                f"Case {case}: features have shape {case_x.shape}, expected "
                f"windows x channels x {case_dim}."
            )
        if bands is None:
            bands = case_bands
            sampling_rate = float(meta["sampling_rate"])
            window_seconds = case_window
            stride_seconds = float(case_config["stride_seconds"])
            context_seconds = case_context
            normalisation = case_normalisation
            feature_config = dict(case_config)
            features_per_channel = case_dim
        else:
            if case_bands != bands:
                raise ValueError("Bands differ between feature files.")
            if not np.isclose(float(meta["sampling_rate"]), sampling_rate):
                raise ValueError("Sampling rates differ between feature files.")
            if not (
                np.isclose(case_window, window_seconds)
                and np.isclose(float(case_config["stride_seconds"]), stride_seconds)
                and np.isclose(case_context, context_seconds)
                and case_normalisation == normalisation
            ):
                raise ValueError("Window settings differ between feature files.")
        loaded.append(
            {
                "case": case,
                "meta": meta,
                "X": case_x,
                "y": case_y,
                "subjects": case_subjects,
                "groups": case_groups,
                "onsets": case_onsets,
                "norm_stats": case_norm_stats,
            }
        )

        for record in meta.get("records", []):
            rel_path = str(record.get("path", ""))
            if not rel_path.startswith(f"{case}/"):
                raise ValueError(f"{rel_path} is not a record of case {case}.")
            records[rel_path] = {
                "case": case,
                "duration_seconds": float(record["duration_seconds"]),
                "seizures": [
                    (float(item[0]), float(item[1]))
                    for item in record.get("seizures", [])
                ],
            }

    # CHB-MIT uses case-specific montages. Keep the channels shared by every
    # loaded case, in the order of the first case, so the feature vectors line up.
    first_channels = [str(name) for name in loaded[0]["meta"]["channels"]]
    shared = set.intersection(
        *({str(name) for name in item["meta"]["channels"]} for item in loaded)
    )
    channels = [name for name in first_channels if name in shared]
    if not channels:
        raise ValueError("No EEG channel is shared by all loaded cases.")

    blocks: dict[str, list[np.ndarray]] = {
        "X": [],
        "y": [],
        "subjects": [],
        "groups": [],
        "onsets": [],
    }
    normalisation_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for item in loaded:
        meta = item["meta"]
        case_channels = [str(name) for name in meta["channels"]]
        indices = [case_channels.index(name) for name in channels]
        blocks["X"].append(item["X"][:, indices, :])
        blocks["y"].append(item["y"])
        blocks["subjects"].append(item["subjects"])
        blocks["groups"].append(item["groups"])
        blocks["onsets"].append(item["onsets"])
        for record_id, (median, scale) in item["norm_stats"].items():
            normalisation_stats[record_id] = (
                median[indices].reshape(-1),
                scale[indices].reshape(-1),
            )

    return Corpus(
        X=np.concatenate(blocks["X"]).astype(np.float32),
        y=np.concatenate(blocks["y"]).astype(str),
        subjects=np.concatenate(blocks["subjects"]).astype(str),
        groups=np.concatenate(blocks["groups"]).astype(str),
        onsets=np.concatenate(blocks["onsets"]).astype(np.float64),
        channels=list(channels or []),
        bands=list(bands or []),
        sampling_rate=sampling_rate,
        window_seconds=window_seconds,
        stride_seconds=stride_seconds,
        records=records,
        cases=selected,
        feature_config=feature_config,
        normalisation=normalisation,
        features_per_channel=features_per_channel,
        normalisation_stats=normalisation_stats,
    )


def prepare_corpus_matrix(
    corpus: Corpus, feature_config: dict | None = None
) -> np.ndarray:
    """Log-compress, normalise per recording and flatten raw window powers."""
    config = feature_config if feature_config else corpus.feature_config or {}
    mode = str(config.get("normalisation", corpus.normalisation or "none"))
    return feature_lib.prepare_feature_matrix(
        corpus.X,
        corpus.groups,
        mode,
        stats=corpus.normalisation_stats or None,
    )


# ---------------------------------------------------------------------------
# Event rule
# ---------------------------------------------------------------------------


def _runs(onsets: np.ndarray, stride_seconds: float) -> list[slice]:
    """Split sorted onsets into runs without a missing-window gap (e.g. guard)."""
    breaks = np.where(np.diff(onsets) > stride_seconds + 1e-6)[0] + 1
    starts = [0, *breaks.tolist()]
    ends = [*breaks.tolist(), len(onsets)]
    return [slice(a, b) for a, b in zip(starts, ends, strict=True) if b > a]


def smooth_probabilities(
    onsets: np.ndarray | Sequence[float],
    probabilities: np.ndarray | Sequence[float],
    smooth_windows: int = 3,
    stride_seconds: float = 1.0,
) -> np.ndarray:
    """Centred moving average of window probabilities inside contiguous runs."""
    probs = np.asarray(probabilities, dtype=np.float64)
    times = np.asarray(onsets, dtype=np.float64)
    if probs.shape != times.shape:
        raise ValueError("onsets and probabilities must have the same length.")
    if smooth_windows <= 1 or len(probs) == 0:
        return probs.copy()
    if not np.all(np.diff(times) >= 0):
        raise ValueError("onsets must be sorted in ascending order.")

    result = probs.copy()
    for run in _runs(times, stride_seconds):
        segment = probs[run]
        width = min(int(smooth_windows), len(segment))
        left = width // 2
        right = width - 1 - left
        padded = np.pad(segment, (left, right), mode="edge")
        smoothed = np.convolve(padded, np.ones(width) / width, mode="valid")
        result[run] = smoothed[: len(segment)]
    return result


def merge_positive_events(
    onsets: np.ndarray | Sequence[float],
    smoothed: np.ndarray | Sequence[float],
    threshold: float,
    window_seconds: float,
    config: EventConfig,
) -> list[tuple[float, float]]:
    """Turn positive windows into events, merged across small gaps."""
    times = np.asarray(onsets, dtype=np.float64)
    scores = np.asarray(smoothed, dtype=np.float64)
    if times.shape != scores.shape:
        raise ValueError("onsets and scores must have the same length.")
    if len(times) and not np.all(np.diff(times) >= 0):
        raise ValueError("onsets must be sorted in ascending order.")

    positive = scores >= float(threshold)
    if not positive.any():
        return []
    starts = times[positive]
    stops = starts + float(window_seconds)
    # Positive windows merge when the next start is within the gap of the
    # previous window's stop. Stops increase with starts, so the previous stop
    # is also the current event's stop.
    breaks = np.where(starts[1:] > stops[:-1] + config.merge_gap_seconds)[0] + 1
    group_starts = np.concatenate(([0], breaks))
    group_ends = np.concatenate((breaks, [len(starts)]))
    events: list[tuple[float, float]] = []
    for first, last in zip(group_starts, group_ends, strict=True):
        start = float(starts[first])
        stop = float(stops[last - 1])
        if stop - start >= config.min_event_seconds - 1e-9:
            events.append((round(start, 3), round(stop, 3)))
    return events


def _partition_records(corpus: Corpus, cases: Sequence[str]) -> list[str]:
    wanted = set(cases)
    return sorted(
        rel_path
        for rel_path in corpus.records
        if rel_path.split("/", 1)[0] in wanted
    )


def _record_scores(
    corpus: Corpus, probabilities: np.ndarray, rel_path: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = corpus.groups == rel_path
    onsets = corpus.onsets[mask]
    probs = np.asarray(probabilities, dtype=np.float64)[mask]
    order = np.argsort(onsets, kind="stable")
    return onsets[order], probs[order], mask


def _detect_from_smoothed(
    onsets: np.ndarray,
    smoothed: np.ndarray,
    threshold: float,
    seizures: Sequence[tuple[float, float]],
    window_seconds: float,
    config: EventConfig,
) -> dict:
    events = merge_positive_events(
        onsets, smoothed, threshold, window_seconds, config
    )
    matched_events: set[int] = set()
    matches: list[dict] = []
    delays: list[float] = []
    for seizure_start, seizure_end in seizures:
        overlapping = [
            (index, event)
            for index, event in enumerate(events)
            if event[1] > seizure_start and event[0] < seizure_end
        ]
        if overlapping:
            index, event = overlapping[0]
            matched_events.add(index)
            delay = float(event[0] - seizure_start)
            delays.append(delay)
            matches.append(
                {
                    "seizure": [seizure_start, seizure_end],
                    "detected": True,
                    "event": [event[0], event[1]],
                    "delay_seconds": round(delay, 3),
                }
            )
        else:
            matches.append(
                {
                    "seizure": [seizure_start, seizure_end],
                    "detected": False,
                    "event": None,
                    "delay_seconds": None,
                }
            )
    false_events = [
        {"start": event[0], "stop": event[1]}
        for index, event in enumerate(events)
        if index not in matched_events
    ]
    return {
        "events": [{"start": start, "stop": stop} for start, stop in events],
        "false_events": false_events,
        "matches": matches,
        "delays": delays,
        "predicted_labels": np.where(smoothed >= threshold, "seizure", "background"),
    }


def _detect_and_match(
    onsets: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    seizures: Sequence[tuple[float, float]],
    window_seconds: float,
    stride_seconds: float,
    config: EventConfig,
) -> dict:
    smoothed = smooth_probabilities(
        onsets, probs, config.smooth_windows, stride_seconds=stride_seconds
    )
    result = _detect_from_smoothed(
        onsets, smoothed, threshold, seizures, window_seconds, config
    )
    result["smoothed"] = smoothed
    return result


def _validation_counts(
    corpus: Corpus,
    probabilities: np.ndarray,
    threshold: float,
    cases: Sequence[str],
    config: EventConfig,
) -> dict:
    detected = 0
    seizures = 0
    false_events = 0
    for rel_path in _partition_records(corpus, cases):
        onsets, probs, _ = _record_scores(corpus, probabilities, rel_path)
        result = _detect_and_match(
            onsets,
            probs,
            threshold,
            corpus.records[rel_path]["seizures"],
            corpus.window_seconds,
            corpus.stride_seconds,
            config,
        )
        detected += sum(1 for match in result["matches"] if match["detected"])
        seizures += len(result["matches"])
        false_events += len(result["false_events"])
    missed = seizures - detected
    denominator = 2 * detected + false_events + missed
    event_f1 = (2 * detected / denominator) if denominator else 0.0
    return {
        "event_f1": float(event_f1),
        "detected": detected,
        "seizures": seizures,
        "false_alarms": false_events,
    }


def choose_threshold(
    corpus: Corpus,
    probabilities: np.ndarray,
    cases: Sequence[str],
    config: EventConfig,
    grid: Sequence[float] = THRESHOLD_GRID,
) -> tuple[float, dict]:
    """Pick the threshold with the best event F1 on validation patients."""
    best_key: tuple[float, float, float] | None = None
    best_threshold = 0.5
    best_stats: dict = {}
    for threshold in grid:
        stats = _validation_counts(
            corpus, probabilities, float(threshold), cases, config
        )
        key = (
            stats["event_f1"],
            -abs(float(threshold) - 0.5),
            -float(threshold),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_stats = stats
    return best_threshold, best_stats


def choose_event_rule(
    corpus: Corpus,
    probabilities: np.ndarray,
    cases: Sequence[str],
    base_config: EventConfig | None = None,
    *,
    grid: Sequence[EventConfig] | None = None,
    thresholds: Sequence[float] = THRESHOLD_GRID,
) -> tuple[float, EventConfig, dict]:
    """Pick threshold and event rule with the best event F1 on validation.

    Every grid point is scored on validation records only. Smoothing is done
    once per rule, then reused for every threshold. Ties go to fewer false
    alarms, then the threshold closest to 0.5, then the lower threshold, and
    finally to the earlier rule in the grid (the old default is first).
    """
    rules: list[EventConfig] = list(grid) if grid is not None else list(EVENT_RULE_GRID)
    if base_config is not None and base_config not in rules:
        rules.insert(0, base_config)
    if not rules:
        raise ValueError("The event rule grid is empty.")

    records = _partition_records(corpus, cases)
    prepared: list[tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]] = []
    for rel_path in records:
        onsets, probs, _ = _record_scores(corpus, probabilities, rel_path)
        seizures = [
            (float(item[0]), float(item[1]))
            for item in corpus.records[rel_path]["seizures"]
        ]
        prepared.append((onsets, probs, seizures))

    best: tuple[tuple[float, float, float, float], float, EventConfig, dict] | None = None
    for rule in rules:
        smoothed_blocks = [
            (
                onsets,
                smooth_probabilities(
                    onsets, probs, rule.smooth_windows, stride_seconds=corpus.stride_seconds
                ),
                seizures,
            )
            for onsets, probs, seizures in prepared
        ]
        for threshold in thresholds:
            detected = 0
            seizures_total = 0
            false_events = 0
            for onsets, smoothed, seizures in smoothed_blocks:
                result = _detect_from_smoothed(
                    onsets,
                    smoothed,
                    float(threshold),
                    seizures,
                    corpus.window_seconds,
                    rule,
                )
                detected += sum(1 for match in result["matches"] if match["detected"])
                seizures_total += len(result["matches"])
                false_events += len(result["false_events"])
            missed = seizures_total - detected
            denominator = 2 * detected + false_events + missed
            event_f1 = (2 * detected / denominator) if denominator else 0.0
            stats = {
                "event_f1": float(event_f1),
                "detected": int(detected),
                "seizures": int(seizures_total),
                "false_alarms": int(false_events),
            }
            key = (
                round(float(event_f1), 12),
                -float(false_events),
                -abs(float(threshold) - 0.5),
                -float(threshold),
            )
            if best is None or key > best[0]:
                best = (key, float(threshold), rule, stats)
    if best is None:
        raise ValueError("No event rule could be scored on validation.")
    _, threshold, rule, stats = best
    stats[
        "event_config"
    ] = {
        "smooth_windows": rule.smooth_windows,
        "min_event_seconds": rule.min_event_seconds,
        "merge_gap_seconds": rule.merge_gap_seconds,
    }
    stats["threshold"] = float(threshold)
    return float(threshold), rule, stats


def event_report(
    corpus: Corpus,
    probabilities: np.ndarray,
    threshold: float,
    cases: Sequence[str],
    config: EventConfig,
) -> dict:
    """Aggregate event and window metrics over the records of ``cases``."""
    record_paths = _partition_records(corpus, cases)
    hours = 0.0
    total_seizures = 0
    total_detected = 0
    total_false = 0
    total_events = 0
    delays: list[float] = []
    matches: list[dict] = []
    false_events: list[dict] = []
    truth_all: list[str] = []
    predicted_all: list[str] = []
    per_patient: dict[str, dict] = {}

    for rel_path in record_paths:
        onsets, probs, mask = _record_scores(corpus, probabilities, rel_path)
        info = corpus.records[rel_path]
        result = _detect_and_match(
            onsets,
            probs,
            threshold,
            info["seizures"],
            corpus.window_seconds,
            corpus.stride_seconds,
            config,
        )
        truth = corpus.y[mask][np.argsort(corpus.onsets[mask], kind="stable")]
        truth_all.extend(truth.tolist())
        predicted_all.extend(result["predicted_labels"].tolist())

        record_hours = float(info["duration_seconds"]) / 3600.0
        detected = sum(1 for match in result["matches"] if match["detected"])
        record_false = len(result["false_events"])
        record_seizures = len(result["matches"])

        case = rel_path.split("/", 1)[0]
        patient = per_patient.setdefault(
            case,
            {
                "hours": 0.0,
                "records": 0,
                "seizures": 0,
                "detected": 0,
                "predicted_events": 0,
                "false_alarms": 0,
                "delays": [],
            },
        )
        patient["hours"] += record_hours
        patient["records"] += 1
        patient["seizures"] += record_seizures
        patient["detected"] += detected
        patient["predicted_events"] += len(result["events"])
        patient["false_alarms"] += record_false
        patient["delays"].extend(result["delays"])

        for match in result["matches"]:
            matches.append({"record": rel_path, **match})
        for event in result["false_events"]:
            false_events.append({"record": rel_path, **event})
        delays.extend(result["delays"])

        hours += record_hours
        total_seizures += record_seizures
        total_detected += detected
        total_false += record_false
        total_events += len(result["events"])

    window_summary = summary(truth_all, predicted_all, labels=list(LABELS))
    patient_report: dict[str, dict] = {}
    for case in sorted(per_patient):
        item = per_patient[case]
        patient_report[case] = {
            "records": item["records"],
            "hours": round(item["hours"], 4),
            "seizures": item["seizures"],
            "detected": item["detected"],
            "sensitivity": (
                float(item["detected"] / item["seizures"])
                if item["seizures"]
                else None
            ),
            "predicted_events": item["predicted_events"],
            "false_alarms": item["false_alarms"],
            "false_alarms_per_hour": (
                float(item["false_alarms"] / item["hours"]) if item["hours"] else None
            ),
        }

    delay_report = None
    if delays:
        values = np.asarray(delays, dtype=np.float64)
        delay_report = {
            "median": float(np.median(values)),
            "mean": float(values.mean()),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return {
        "patients": len(patient_report),
        "records": len(record_paths),
        "hours": round(hours, 4),
        "windows": int(len(truth_all)),
        "window_accuracy": window_summary["accuracy"],
        "window_balanced_accuracy": window_summary["balanced_accuracy"],
        "window_macro_f1": window_summary["macro_f1"],
        "window_confusion_matrix": window_summary["confusion_matrix"],
        "seizures": total_seizures,
        "detected": total_detected,
        "sensitivity": (
            float(total_detected / total_seizures) if total_seizures else None
        ),
        "predicted_events": total_events,
        "false_alarms": total_false,
        "false_alarms_per_hour": (
            float(total_false / hours) if hours > 0 else None
        ),
        "detection_delay_seconds": delay_report,
        "matches": matches,
        "false_alarm_events": false_events,
        "per_patient": patient_report,
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


class XGBoostSeizureModel:
    """Native XGBoost booster wrapper. No scikit-learn import is used."""

    def __init__(self, booster: object, rounds: int | None = None) -> None:
        self.booster = booster
        total = int(booster.num_boosted_rounds())  # type: ignore[attr-defined]
        self.rounds = int(rounds) if rounds else total
        if self.rounds < 1 or self.rounds > total:
            raise ValueError("XGBoost rounds are outside the saved booster.")

    @property
    def num_features(self) -> int:
        return int(self.booster.num_features())  # type: ignore[attr-defined]

    def logits(self, scaled: np.ndarray) -> np.ndarray:
        import xgboost as xgb

        matrix = xgb.DMatrix(np.asarray(scaled, dtype=np.float32))
        values = self.booster.predict(  # type: ignore[attr-defined]
            matrix,
            output_margin=True,
            iteration_range=(0, self.rounds),
        )
        return np.asarray(values, dtype=np.float64)


def checkpoint_model_type(checkpoint: dict) -> str:
    value = str(checkpoint.get("model_type") or "logistic")
    if value not in MODEL_TYPES:
        raise ValueError(f"Unknown checkpoint model type: {value}.")
    return value


def checkpoint_architecture(checkpoint: dict) -> str:
    explicit = str(checkpoint.get("architecture") or "").strip()
    if explicit:
        return explicit
    return LEGACY_ARCHITECTURES[checkpoint_model_type(checkpoint)]


def predict_seizure_logits(
    model: nn.Module | XGBoostSeizureModel,
    matrix: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Seizure log-odds for each window before temperature scaling."""
    scaled = baseline.apply_scaler(matrix, mean, std)
    if isinstance(model, XGBoostSeizureModel):
        return model.logits(scaled)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(scaled)).numpy()
    return (logits[:, 1] - logits[:, 0]).astype(np.float64)


def predict_seizure_probability(
    model: nn.Module | XGBoostSeizureModel,
    matrix: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """Calibrated probability of the seizure class for each window."""
    logits = predict_seizure_logits(model, matrix, mean, std)
    return calibration.temperature_probabilities(logits, temperature)


def _train_xgboost(
    matrix: np.ndarray,
    y_index: np.ndarray,
    masks: dict[str, np.ndarray],
    config: SeizureModelConfig,
) -> tuple[XGBoostSeizureModel, int, int]:
    """Train XGBoost with native API and early stopping on validation AUCPR."""
    import xgboost as xgb

    train_mask = masks["train"]
    validation_mask = masks["validation"]
    positive = int((y_index[train_mask] == 1).sum())
    negative = int((y_index[train_mask] == 0).sum())
    if positive == 0 or negative == 0:
        raise ValueError("XGBoost training needs both classes in the training split.")
    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "max_depth": int(config.xgb_max_depth),
        "eta": float(config.xgb_eta),
        "subsample": float(config.xgb_subsample),
        "colsample_bytree": float(config.xgb_colsample),
        "min_child_weight": float(config.xgb_min_child_weight),
        "lambda": float(config.xgb_reg_lambda),
        "scale_pos_weight": float(negative / positive)
        if config.class_weighting == "balanced"
        else 1.0,
        "seed": int(config.seed),
        "nthread": max(1, int(config.num_threads)),
    }
    dtrain = xgb.DMatrix(
        np.asarray(matrix[train_mask], dtype=np.float32),
        label=y_index[train_mask].astype(np.float32),
    )
    dvalidation = xgb.DMatrix(
        np.asarray(matrix[validation_mask], dtype=np.float32),
        label=y_index[validation_mask].astype(np.float32),
    )
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=int(config.epochs),
        evals=[(dvalidation, "validation")],
        early_stopping_rounds=int(config.patience),
        verbose_eval=False,
    )
    rounds_run = int(booster.num_boosted_rounds())
    best_round = int(getattr(booster, "best_iteration", rounds_run - 1)) + 1
    best_round = max(1, min(best_round, rounds_run))
    return XGBoostSeizureModel(booster, best_round), best_round, rounds_run


def train_seizure_model(
    corpus: Corpus,
    *,
    config: SeizureModelConfig = SeizureModelConfig(),
    output_dir: Path | None = None,
    progress: Callable[[str], None] | None = print,
) -> dict:
    event_cfg = config.event_config()
    y = np.asarray(corpus.y).astype(str)
    unknown = sorted(set(y.tolist()) - set(LABELS))
    if unknown:
        raise ValueError(f"Unexpected labels in the corpus: {unknown}.")

    split = chbmit.patient_split(
        corpus.cases, seed=config.split_seed, fractions=config.fractions
    )
    masks = {
        partition: np.isin(corpus.subjects, split["cases"][partition])
        for partition in ("train", "validation", "test")
    }
    for partition, mask in masks.items():
        if not mask.any():
            raise ValueError(
                f"The {partition} partition has no windows. Add more patients first."
            )
    for partition in ("validation", "test"):
        seizures = sum(
            len(corpus.records[rel_path]["seizures"])
            for rel_path in _partition_records(corpus, split["cases"][partition])
        )
        if seizures == 0:
            raise ValueError(
                f"The {partition} partition has no labelled seizure. Add a seizure "
                "record for these patients or change the split."
            )

    matrix = prepare_corpus_matrix(corpus)
    mean, std = baseline.fit_scaler(matrix[masks["train"]])
    scaled = baseline.apply_scaler(matrix, mean, std)
    y_index = np.where(y == "seizure", 1, 0).astype(np.int64)
    weights = (
        baseline._class_weights(y_index[masks["train"]], len(LABELS))
        if config.class_weighting == "balanced"
        else np.ones(len(LABELS), dtype=np.float64)
    )

    if config.model == "xgboost":
        model, best_epoch, epoch = _train_xgboost(matrix, y_index, masks, config)
        best_score = 0.0
    else:
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        # Tiny batches on a linear model are dominated by thread overhead.
        torch.set_num_threads(max(1, int(config.num_threads)))
        model = baseline.build_model(scaled.shape[1], len(LABELS))
        optimiser = torch.optim.Adam(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        loss_function = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
        x_train = torch.from_numpy(scaled[masks["train"]])
        y_train = torch.from_numpy(y_index[masks["train"]])
        x_validation = torch.from_numpy(scaled[masks["validation"]])
        validation_labels = y[masks["validation"]].tolist()

        best_state: dict | None = None
        best_score = -1.0
        best_epoch = 0
        since_best = 0
        epoch = 0
        for epoch in range(1, config.epochs + 1):
            model.train()
            order = torch.randperm(len(x_train))
            for start in range(0, len(order), config.batch_size):
                batch = order[start : start + config.batch_size]
                optimiser.zero_grad()
                loss = loss_function(model(x_train[batch]), y_train[batch])
                loss.backward()
                optimiser.step()

            model.eval()
            with torch.no_grad():
                predicted = model(x_validation).argmax(dim=1).numpy()
            predicted_labels = np.where(predicted == 1, "seizure", "background").tolist()
            score = balanced_accuracy(validation_labels, predicted_labels, list(LABELS))
            if score > best_score:
                best_score = score
                best_epoch = epoch
                since_best = 0
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
            else:
                since_best += 1
                if since_best >= config.patience:
                    break

        if best_state is None:
            raise ValueError("Training did not produce a checkpoint.")
        model.load_state_dict(best_state)

    logits = predict_seizure_logits(model, matrix, mean, std)
    temperature = 1.0
    if config.temperature_scaling:
        temperature = calibration.fit_temperature(
            y[masks["validation"]], logits[masks["validation"]]
        )
    raw_probability = calibration.temperature_probabilities(logits, 1.0)
    seizure_probability = calibration.temperature_probabilities(logits, temperature)

    base_rule = config.event_config()
    if config.tune_event_rule:
        threshold, event_cfg, threshold_stats = choose_event_rule(
            corpus, seizure_probability, split["cases"]["validation"], base_rule
        )
    else:
        threshold, threshold_stats = choose_threshold(
            corpus, seizure_probability, split["cases"]["validation"], base_rule
        )
        event_cfg = base_rule
        threshold_stats = {
            **threshold_stats,
            "threshold": float(threshold),
            "event_config": {
                "smooth_windows": event_cfg.smooth_windows,
                "min_event_seconds": event_cfg.min_event_seconds,
                "merge_gap_seconds": event_cfg.merge_gap_seconds,
            },
        }

    calibration_payload = {
        "method": (
            "Equal-width probability bins comparing mean predicted probability "
            "with observed seizure fraction on the exported labelled windows. "
            "Temperature scaling (one factor fitted on validation windows by "
            "negative log-likelihood) is applied before the bins."
        ),
        "temperature": round(float(temperature), 6),
        "fitted_on": "validation",
        "bins": {
            partition: calibration_report(
                corpus.y[masks[partition]], seizure_probability[masks[partition]]
            )
            for partition in ("validation", "test")
        },
        "uncalibrated_bins": {
            partition: calibration_report(
                corpus.y[masks[partition]], raw_probability[masks[partition]]
            )
            for partition in ("validation", "test")
        },
    }

    def evaluate(partition: str) -> dict:
        report = event_report(
            corpus,
            seizure_probability,
            threshold,
            split["cases"][partition],
            event_cfg,
        )
        report["partition"] = partition
        if progress:
            sensitivity = report["sensitivity"]
            progress(
                f"{partition}: {report['patients']} patients, "
                f"{report['records']} records, "
                f"seizures {report['detected']}/{report['seizures']} "
                f"(sensitivity {sensitivity:.3f}), "
                f"false alarms {report['false_alarms']} "
                f"({report['false_alarms_per_hour']:.3f}/h), "
                f"window balanced accuracy {report['window_balanced_accuracy']:.3f}"
            )
        return report

    validation = evaluate("validation")
    test = evaluate("test")
    model_description = MODEL_DESCRIPTIONS[config.model]
    architecture = MODEL_ARCHITECTURES[config.model]
    feature_config = dict(corpus.feature_config)
    feature_config.setdefault("window_seconds", corpus.window_seconds)
    feature_config.setdefault("stride_seconds", corpus.stride_seconds)
    feature_config.setdefault("sampling_rate", corpus.sampling_rate)
    feature_config.setdefault("bands", list(corpus.bands))
    event_payload = {
        "smooth_windows": event_cfg.smooth_windows,
        "min_event_seconds": event_cfg.min_event_seconds,
        "merge_gap_seconds": event_cfg.merge_gap_seconds,
    }
    config_payload = {**asdict(config), **event_payload}
    if progress:
        if config.model == "xgboost":
            progress(
                f"best round {best_epoch} by validation AUCPR; threshold "
                f"{threshold:.3f}; event rule {event_payload}; temperature "
                f"{temperature:.3f} (validation event F1 "
                f"{threshold_stats['event_f1']:.3f})"
            )
        else:
            progress(
                f"best epoch {best_epoch} with validation window balanced accuracy "
                f"{best_score:.3f}; threshold {threshold:.3f}; event rule "
                f"{event_payload}; temperature {temperature:.3f} "
                f"(validation event F1 {threshold_stats['event_f1']:.3f})"
            )

    run = {
        "dataset": "chbmit",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model_description,
        "architecture": architecture,
        "model_type": config.model,
        "labels": list(LABELS),
        "channels": list(corpus.channels),
        "feature_config": feature_config,
        "config": config_payload,
        "event_config": event_payload,
        "temperature": round(float(temperature), 6),
        "threshold": threshold,
        "threshold_rule": (
            "chosen on validation patients to maximise event F1 together with "
            "the event rule (smoothing width, merge gap, minimum event duration); "
            "ties go to fewer false alarms, then the threshold closest to 0.5"
        ),
        "threshold_validation_stats": threshold_stats,
        "split": split,
        "train_samples": int(masks["train"].sum()),
        "validation_samples": int(masks["validation"].sum()),
        "test_samples": int(masks["test"].sum()),
        "class_weights": {
            label: round(float(value), 6)
            for label, value in zip(LABELS, weights, strict=True)
        },
        "calibration": calibration_payload,
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "validation": validation,
        "test": test,
        "note": (
            "Test metrics come from held-out patients only. Sensitivity and "
            "false alarms are event-level counts on a small test set. This is "
            "a research result, not a diagnosis."
        ),
    }

    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        checkpoint_payload: dict = {
            "feature_mean": mean,
            "feature_std": std,
            "labels": list(LABELS),
            "threshold": threshold,
            "input_shape": list(corpus.X.shape[1:]),
            "channels": list(corpus.channels),
            "config": config_payload,
            "cases": corpus.cases,
            "split": split,
            "calibration": calibration_payload,
            "model_type": config.model,
            "architecture": architecture,
            "temperature": float(temperature),
            "feature_config": feature_config,
        }
        if config.model == "xgboost":
            model.booster.save_model(str(output / "booster.json"))
            checkpoint_payload["booster_file"] = "booster.json"
            checkpoint_payload["best_rounds"] = int(model.rounds)
        else:
            checkpoint_payload["state_dict"] = model.state_dict()
        torch.save(checkpoint_payload, output / "model.pt")
        (output / "metrics.json").write_text(json.dumps(run, indent=2) + "\n")
        (output / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    return run


def load_checkpoint(
    path: Path,
) -> tuple[nn.Module | XGBoostSeizureModel, dict]:
    path = Path(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint_model_type(checkpoint) == "xgboost":
        import xgboost as xgb

        booster_name = str(checkpoint.get("booster_file") or "booster.json")
        booster_path = path.parent / booster_name
        if not booster_path.is_file():
            raise ValueError(f"The XGBoost model file is missing: {booster_name}.")
        booster = xgb.Booster(model_file=str(booster_path))
        rounds = checkpoint.get("best_rounds")
        return XGBoostSeizureModel(booster, int(rounds) if rounds else None), checkpoint
    model = baseline.build_model(
        int(np.prod(checkpoint["input_shape"])), len(checkpoint["labels"])
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def run_from_features(
    features_dir: Path,
    output_dir: Path,
    *,
    config: SeizureModelConfig = SeizureModelConfig(),
    progress: Callable[[str], None] | None = print,
) -> dict:
    corpus = load_corpus(features_dir)
    return train_seizure_model(
        corpus, config=config, output_dir=output_dir, progress=progress
    )


def run_seed_study(
    features_dir: Path,
    output_root: Path,
    *,
    seeds: Sequence[int] = (42, 43, 44),
    config: SeizureModelConfig = SeizureModelConfig(),
    progress: Callable[[str], None] | None = print,
) -> dict:
    """Train one model per seed and summarise the held-out test metrics."""
    corpus = load_corpus(features_dir)
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    runs: list[dict] = []

    for seed in seeds:
        seed_config = SeizureModelConfig(
            **{**asdict(config), "seed": int(seed)}
        )
        run = train_seizure_model(
            corpus,
            config=seed_config,
            output_dir=output / f"seed-{seed}",
            progress=None,
        )
        test = run["test"]
        delay = test["detection_delay_seconds"]
        calibration_bins = run.get("calibration", {}) or {}
        calibrated_test = (calibration_bins.get("bins") or {}).get("test") or {}
        uncalibrated_test = (calibration_bins.get("uncalibrated_bins") or {}).get("test") or {}
        entry = {
            "seed": int(seed),
            "threshold": run["threshold"],
            "temperature": run.get("temperature"),
            "event_config": run.get("event_config"),
            "test_sensitivity": test["sensitivity"],
            "test_detected": test["detected"],
            "test_seizures": test["seizures"],
            "test_false_alarms": test["false_alarms"],
            "test_false_alarms_per_hour": test["false_alarms_per_hour"],
            "test_detection_delay_median_seconds": (
                delay["median"] if delay else None
            ),
            "test_window_balanced_accuracy": test["window_balanced_accuracy"],
            "test_window_accuracy": test["window_accuracy"],
            "test_ece": calibrated_test.get("ece"),
            "uncalibrated_test_ece": uncalibrated_test.get("ece"),
            "best_epoch": run["best_epoch"],
            "epochs_run": run["epochs_run"],
            "per_patient": test["per_patient"],
        }
        runs.append(entry)
        if progress:
            progress(
                f"seed {seed}: threshold {run['threshold']:.3f}, "
                f"test sensitivity {entry['test_sensitivity']:.3f} "
                f"({entry['test_detected']}/{entry['test_seizures']}), "
                f"false alarms {entry['test_false_alarms_per_hour']:.3f}/h, "
                f"window balanced accuracy "
                f"{entry['test_window_balanced_accuracy']:.3f}"
            )

    delays = [
        entry["test_detection_delay_median_seconds"]
        for entry in runs
        if entry["test_detection_delay_median_seconds"] is not None
    ]
    summary_payload = {
        "dataset": "chbmit",
        "model": MODEL_DESCRIPTIONS[config.model],
        "architecture": MODEL_ARCHITECTURES[config.model],
        "features": str(features_dir),
        "cases": corpus.cases,
        "seeds": [int(seed) for seed in seeds],
        "split_seed": config.split_seed,
        "fractions": list(config.fractions),
        "test_sensitivity": summarise([entry["test_sensitivity"] for entry in runs]),
        "test_false_alarms_per_hour": summarise(
            [entry["test_false_alarms_per_hour"] for entry in runs]
        ),
        "test_window_balanced_accuracy": summarise(
            [entry["test_window_balanced_accuracy"] for entry in runs]
        ),
        "test_window_accuracy": summarise(
            [entry["test_window_accuracy"] for entry in runs]
        ),
        "test_detection_delay_median_seconds": (
            summarise(delays) if delays else None
        ),
        "runs": runs,
        "note": (
            "Standard deviation is the sample standard deviation over seeds "
            "(ddof=1). The patient split is fixed across seeds. Test metrics "
            "come from held-out patients only."
        ),
    }
    (output / "summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    return summary_payload


def parse_seeds(text: str) -> tuple[int, ...]:
    seeds = tuple(int(part) for part in text.replace(" ", "").split(",") if part)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Give one or more different seeds, for example 42,43,44.")
    return seeds


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the CHB-MIT seizure model."
    )
    parser.add_argument("--features", default="data/features/chbmit")
    parser.add_argument("--output", default="models/seizure-chbmit")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=SeizureModelConfig.epochs)
    parser.add_argument("--model", choices=MODEL_TYPES, default=SeizureModelConfig.model)
    parser.add_argument(
        "--class-weighting", choices=("balanced", "none"), default="none"
    )
    args = parser.parse_args(argv)

    try:
        seeds = parse_seeds(args.seeds)
        config = SeizureModelConfig(
            epochs=args.epochs,
            model=args.model,
            class_weighting=args.class_weighting,
        )
        summary_payload = run_seed_study(
            Path(args.features), Path(args.output), seeds=seeds, config=config
        )
    except (ValueError, FileNotFoundError, DatasetError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for key, label in (
        ("test_sensitivity", "test sensitivity"),
        ("test_false_alarms_per_hour", "test false alarms per hour"),
        ("test_window_balanced_accuracy", "test window balanced accuracy"),
    ):
        stats = summary_payload[key]
        print(
            f"{label}: mean {stats['mean']:.3f}, std {stats['std']:.3f}, "
            f"range {stats['min']:.3f}-{stats['max']:.3f}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
