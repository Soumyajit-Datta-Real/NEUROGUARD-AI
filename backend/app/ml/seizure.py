"""Seizure detection on CHB-MIT: training and event-level evaluation.

The model is logistic regression on the window band powers from
``app.ml.chbmit_export``. It follows the Step 4 baseline rules:

- The split is patient-wise (``chbmit.patient_split``). It is fixed at split
  seed 42 for every model seed, so the spread over seeds shows training
  randomness only.
- The feature scaler uses training patients only.
- Validation patients pick the best epoch and the probability threshold.
- Test patients are scored once with that checkpoint and threshold.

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
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn

from app.datasets import chbmit
from app.datasets.errors import DatasetError
from app.ml import baseline
from app.ml.calibration import calibration_report
from app.ml.metrics import balanced_accuracy, summary
from app.ml.seed_study import summarise

LABELS = ("background", "seizure")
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


@dataclass(frozen=True)
class SeizureModelConfig:
    epochs: int = 200
    learning_rate: float = 0.01
    weight_decay: float = 1e-3
    batch_size: int = 64
    patience: int = 30
    seed: int = 42
    split_seed: int = 42
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
    smooth_windows: int = 3
    min_event_seconds: float = 4.0
    merge_gap_seconds: float = 1.0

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

    loaded: list[tuple[str, dict, np.ndarray]] = []
    bands: list[str] | None = None
    sampling_rate = 0.0
    window_seconds = 0.0
    stride_seconds = 0.0
    records: dict[str, dict] = {}

    for case in selected:
        folder = root / case
        archive = np.load(folder / "features.npz", allow_pickle=False)
        meta_path = folder / "meta.json"
        if not meta_path.is_file():
            raise ValueError(f"{meta_path} is missing.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        case_bands = [str(name) for name in meta["bands"]]
        case_config = meta.get("config", {})
        if bands is None:
            bands = case_bands
            sampling_rate = float(meta["sampling_rate"])
            window_seconds = float(case_config["window_seconds"])
            stride_seconds = float(case_config["stride_seconds"])
        else:
            if case_bands != bands:
                raise ValueError("Bands differ between feature files.")
            if not np.isclose(float(meta["sampling_rate"]), sampling_rate):
                raise ValueError("Sampling rates differ between feature files.")
            if not (
                np.isclose(float(case_config["window_seconds"]), window_seconds)
                and np.isclose(float(case_config["stride_seconds"]), stride_seconds)
            ):
                raise ValueError("Window settings differ between feature files.")
        loaded.append((case, meta, np.asarray(archive["X"], dtype=np.float32)))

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
    first_channels = [str(name) for name in loaded[0][1]["channels"]]
    shared = set.intersection(
        *({str(name) for name in meta["channels"]} for _, meta, _ in loaded)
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
    for case, meta, X in loaded:
        folder = root / case
        archive = np.load(folder / "features.npz", allow_pickle=False)
        case_channels = [str(name) for name in meta["channels"]]
        indices = [case_channels.index(name) for name in channels]
        blocks["X"].append(X[:, indices, :])
        blocks["y"].append(np.asarray(archive["y"]).astype(str))
        blocks["subjects"].append(np.asarray(archive["subjects"]).astype(str))
        blocks["groups"].append(np.asarray(archive["groups"]).astype(str))
        blocks["onsets"].append(np.asarray(archive["onsets"], dtype=np.float64))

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
    events: list[tuple[float, float]] = []
    current: tuple[float, float] | None = None
    for onset, flag in zip(times, positive, strict=True):
        if not flag:
            continue
        start = float(onset)
        stop = start + float(window_seconds)
        if current is not None and start <= current[1] + config.merge_gap_seconds:
            current = (current[0], max(current[1], stop))
        else:
            if current is not None:
                events.append(current)
            current = (start, stop)
    if current is not None:
        events.append(current)
    return [
        (round(start, 3), round(stop, 3))
        for start, stop in events
        if stop - start >= config.min_event_seconds - 1e-9
    ]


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
        "smoothed": smoothed,
        "predicted_labels": np.where(smoothed >= threshold, "seizure", "background"),
    }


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


def predict_seizure_probability(
    model: nn.Module, matrix: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Probability of the seizure class for each window."""
    scaled = baseline.apply_scaler(matrix, mean, std)
    model.eval()
    with torch.no_grad():
        probabilities = torch.softmax(model(torch.from_numpy(scaled)), dim=1).numpy()
    return probabilities[:, 1].astype(np.float64)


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

    matrix = baseline.prepare_matrix(corpus.X, log_power=True)
    mean, std = baseline.fit_scaler(matrix[masks["train"]])
    scaled = baseline.apply_scaler(matrix, mean, std)
    y_index = np.where(y == "seizure", 1, 0).astype(np.int64)
    weights = baseline._class_weights(y_index[masks["train"]], len(LABELS))

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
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
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
        else:
            since_best += 1
            if since_best >= config.patience:
                break

    if best_state is None:
        raise ValueError("Training did not produce a checkpoint.")
    model.load_state_dict(best_state)

    seizure_probability = predict_seizure_probability(model, matrix, mean, std)
    threshold, threshold_stats = choose_threshold(
        corpus, seizure_probability, split["cases"]["validation"], event_cfg
    )
    calibration = {
        "method": (
            "Equal-width probability bins; mean predicted probability against "
            "observed seizure fraction on the exported labelled windows."
        ),
        "bins": {
            partition: calibration_report(corpus.y[masks[partition]], seizure_probability[masks[partition]])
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
    if progress:
        progress(
            f"best epoch {best_epoch} with validation window balanced accuracy "
            f"{best_score:.3f}; threshold {threshold:.3f} "
            f"(validation event F1 {threshold_stats['event_f1']:.3f})"
        )

    run = {
        "dataset": "chbmit",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "logistic regression on window band powers",
        "labels": list(LABELS),
        "channels": list(corpus.channels),
        "config": asdict(config),
        "threshold": threshold,
        "threshold_rule": (
            "chosen on validation patients to maximise event F1; ties go to the "
            "threshold closest to 0.5"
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
        "calibration": calibration,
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
        torch.save(
            {
                "state_dict": model.state_dict(),
                "feature_mean": mean,
                "feature_std": std,
                "labels": list(LABELS),
                "threshold": threshold,
                "input_shape": list(corpus.X.shape[1:]),
                "channels": list(corpus.channels),
                "config": asdict(config),
                "cases": corpus.cases,
                "split": split,
                "calibration": calibration,
            },
            output / "model.pt",
        )
        (output / "metrics.json").write_text(json.dumps(run, indent=2) + "\n")
        (output / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    return run


def load_checkpoint(path: Path) -> tuple[nn.Module, dict]:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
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
        entry = {
            "seed": int(seed),
            "threshold": run["threshold"],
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
        "model": "logistic regression on window band powers",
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
    args = parser.parse_args(argv)

    try:
        seeds = parse_seeds(args.seeds)
        config = SeizureModelConfig(epochs=args.epochs)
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
