"""Evaluate a seizure checkpoint on held-out patients and store the metrics.

This module replaces hand-copied metrics with one reproducible run that reads
the exported CHB-MIT features, scores the chosen partition with the saved
checkpoint, and stores the measured result in the ``research_evaluations``
table.

Example command::

    python -m app.ml.evaluation --features data/features/chbmit \
        --model-dir seizure-chbmit/seed-42,seizure-chbmit/seed-43,seizure-chbmit/seed-44 \
        --model-name seizure-chbmit-seed42,seizure-chbmit-seed43,seizure-chbmit-seed44

What is measured:

- Window level at the saved threshold: confusion matrix, AUROC, AUPRC,
  sensitivity (recall), specificity, precision, F1 and accuracy.
- Event level: detected seizures, sensitivity, precision, F1, false alarms and
  false alarms per hour.
- Per-subject and per-recording results.
- 95% bootstrap confidence intervals: windows for window metrics, records for
  event metrics.
- Temperature-scaled probability calibration: Brier score, ECE and reliability bins.
- Error analysis: missed seizures, false-alarm events and the most uncertain
  windows.

Processing time covers feature loading, scoring and metric calculation. It
excludes database writes. This is a research tool, not a medical device.
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import AuditLog, ResearchEvaluation
from app.db.session import init_db, session_scope
from app.ml import calibration, seizure
from app.ml import metrics as metric_functions

ARCHITECTURE = "logistic_regression_bandpower"
CALIBRATION_BINS = 10
MAX_ERROR_WINDOWS = 10


def _ratio(numerator: float, denominator: float) -> float | None:
    if denominator <= 0:
        return None
    return round(float(numerator) / float(denominator), 6)


def _event_stats(
    *, hours: float, seizures: int, detected: int, predicted_events: int, false_alarms: int
) -> dict[str, Any]:
    sensitivity = _ratio(detected, seizures)
    precision = _ratio(detected, predicted_events)
    f1 = None
    if (
        sensitivity is not None
        and precision is not None
        and sensitivity + precision > 0
    ):
        f1 = round(2.0 * sensitivity * precision / (sensitivity + precision), 6)
    return {
        "hours": round(float(hours), 4),
        "seizures": int(seizures),
        "detected": int(detected),
        "sensitivity": sensitivity,
        "precision": precision,
        "f1": f1,
        "predicted_events": int(predicted_events),
        "false_alarms": int(false_alarms),
        "false_alarms_per_hour": (
            round(float(false_alarms) / float(hours), 4) if hours > 0 else None
        ),
    }


def _delay_stats(delays: Sequence[float]) -> dict[str, float] | None:
    if not delays:
        return None
    values = np.asarray(delays, dtype=np.float64)
    return {
        "median": round(float(np.median(values)), 3),
        "mean": round(float(values.mean()), 3),
        "min": round(float(values.min()), 3),
        "max": round(float(values.max()), 3),
    }


def _safe_auc(truth: np.ndarray, scores: np.ndarray) -> tuple[float | None, float | None]:
    try:
        return (
            round(metric_functions.roc_auc_binary(truth, scores), 6),
            round(metric_functions.average_precision_binary(truth, scores), 6),
        )
    except ValueError:
        return None, None


def _safe_curves(truth: np.ndarray, scores: np.ndarray) -> tuple[dict, dict]:
    try:
        return (
            metric_functions.roc_curve_binary(truth, scores),
            metric_functions.precision_recall_curve_binary(truth, scores),
        )
    except ValueError:
        return (
            {"fpr": [], "tpr": [], "thresholds": []},
            {"recall": [], "precision": [], "thresholds": []},
        )


def _threshold_metric(
    truth: np.ndarray, scores: np.ndarray, threshold: float, key: str
) -> float:
    value = metric_functions.binary_threshold_summary(truth, scores, threshold)[key]
    if value is None:
        raise ValueError(f"{key} is undefined for this sample.")
    return float(value)


def _window_intervals(
    truth: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, list[float] | None]:
    functions = {
        "auroc": metric_functions.roc_auc_binary,
        "auprc": metric_functions.average_precision_binary,
    }
    for output_key, source_key in (
        ("precision", "precision"),
        ("recall", "sensitivity"),
        ("specificity", "specificity"),
        ("f1", "f1"),
        ("accuracy", "accuracy"),
    ):
        functions[output_key] = (
            lambda y, values, metric_key=source_key: _threshold_metric(
                y, values, threshold, metric_key
            )
        )
    intervals: dict[str, list[float] | None] = {}
    for name, function in functions.items():
        try:
            low, high = metric_functions.bootstrap_ci(
                function, truth, scores, n_boot=n_boot, seed=seed
            )
        except ValueError:
            intervals[name] = None
        else:
            intervals[name] = [round(float(low), 6), round(float(high), 6)]
    return intervals


def _event_intervals(
    records: Sequence[dict[str, Any]], *, n_boot: int, seed: int
) -> dict[str, list[float] | None]:
    keys = ("sensitivity", "precision", "f1", "false_alarms_per_hour")
    values: dict[str, list[float]] = {key: [] for key in keys}
    if not records:
        return {key: None for key in keys}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        order = rng.integers(0, len(records), size=len(records))
        chosen = [records[int(index)] for index in order]
        stats = _event_stats(
            hours=sum(float(item["hours"]) for item in chosen),
            seizures=sum(int(item["seizures"]) for item in chosen),
            detected=sum(int(item["detected"]) for item in chosen),
            predicted_events=sum(int(item["predicted_events"]) for item in chosen),
            false_alarms=sum(int(item["false_alarms"]) for item in chosen),
        )
        for key in keys:
            value = stats[key]
            if value is not None:
                values[key].append(float(value))
    return {
        key: (
            [
                round(float(np.percentile(items, 2.5)), 6),
                round(float(np.percentile(items, 97.5)), 6),
            ]
            if items
            else None
        )
        for key, items in values.items()
    }


def evaluate_model(
    features_dir: Path,
    checkpoint_path: Path,
    *,
    model_name: str,
    model_version: str = "0.1.0",
    architecture: str = ARCHITECTURE,
    dataset: str = "chbmit",
    partition: str = "test",
    n_boot: int = 200,
    bootstrap_seed: int = 0,
    progress=None,
) -> dict[str, Any]:
    """Score one checkpoint on one split partition and return all metrics."""
    started = time.perf_counter()
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.is_file():
        raise ValueError(f"The model checkpoint is missing: {checkpoint_file}")
    corpus = seizure.load_corpus(Path(features_dir))
    model, checkpoint = seizure.load_checkpoint(checkpoint_file)
    split = checkpoint.get("split")
    if not isinstance(split, dict) or not isinstance(split.get("cases"), dict):
        raise ValueError("The checkpoint has no patient split.")
    cases = [str(case) for case in split["cases"].get(partition, [])]
    if not cases:
        raise ValueError(f"The checkpoint split has no cases for partition '{partition}'.")
    test_mask = np.isin(corpus.subjects, cases)
    if not test_mask.any():
        raise ValueError(f"No exported windows match the {partition} cases {cases}.")

    config = checkpoint.get("config") or {}
    event_config = seizure.EventConfig(
        int(config.get("smooth_windows", 3)),
        float(config.get("min_event_seconds", 4.0)),
        float(config.get("merge_gap_seconds", 1.0)),
    )
    threshold = float(checkpoint["threshold"])
    model_type = seizure.checkpoint_model_type(checkpoint)
    architecture = str(
        checkpoint.get("architecture")
        or (ARCHITECTURE if model_type == "logistic" else "xgboost_bandpower")
    )
    temperature = float(checkpoint.get("temperature", 1.0))

    test_indices = np.flatnonzero(test_mask)
    feature_matrix = seizure.prepare_corpus_matrix(
        corpus, checkpoint.get("feature_config")
    )
    expected_features = int(np.prod(checkpoint.get("input_shape", [])))
    if expected_features and feature_matrix.shape[1] != expected_features:
        raise ValueError(
            f"The checkpoint expects {expected_features} features per window but "
            f"the exported features have {feature_matrix.shape[1]}. Re-export the "
            "features or use a matching checkpoint."
        )
    matrix = feature_matrix[test_mask]
    raw_test = seizure.predict_seizure_probability(
        model,
        matrix,
        checkpoint["feature_mean"],
        checkpoint["feature_std"],
        temperature,
    )
    if progress:
        progress(f"scored {len(test_indices)} {partition} windows")

    record_paths = sorted(
        rel_path
        for rel_path in corpus.records
        if rel_path.split("/", 1)[0] in set(cases)
    )
    if not record_paths:
        raise ValueError(f"No exported record matches the {partition} cases.")
    position = np.full(len(corpus.y), -1, dtype=np.int64)
    position[test_indices] = np.arange(len(test_indices))

    test_truth_strings = np.asarray(corpus.y[test_mask]).astype(str)
    calibration_report = calibration.calibration_report(
        test_truth_strings, raw_test, bins=CALIBRATION_BINS
    )

    truth_blocks: list[np.ndarray] = []
    score_blocks: list[np.ndarray] = []
    per_recording: list[dict[str, Any]] = []
    subject_state: dict[str, dict[str, Any]] = {}
    matches: list[dict[str, Any]] = []
    false_alarm_events: list[dict[str, Any]] = []
    delays: list[float] = []
    background_heaps: list[tuple[float, float, str, str, float]] = []
    seizure_heaps: list[tuple[float, float, str, str, float]] = []

    for rel_path in record_paths:
        record_indices = np.flatnonzero(corpus.groups == rel_path)
        if record_indices.size == 0 or (position[record_indices] < 0).any():
            continue
        order = np.argsort(corpus.onsets[record_indices], kind="stable")
        indices = record_indices[order]
        onsets = np.asarray(corpus.onsets[indices], dtype=np.float64)
        raw_probability = raw_test[position[indices]]
        labels = np.asarray(corpus.y[indices]).astype(str)

        info = corpus.records[rel_path]
        subject = str(info.get("case") or rel_path.split("/", 1)[0])
        seizures = [
            (float(item[0]), float(item[1])) for item in info.get("seizures", [])
        ]
        detection = seizure._detect_and_match(
            onsets,
            raw_probability,
            threshold,
            seizures,
            corpus.window_seconds,
            corpus.stride_seconds,
            event_config,
        )
        smoothed = detection["smoothed"]
        events = detection["events"]
        truth_binary = (labels == "seizure").astype(int)
        counts = metric_functions.binary_threshold_summary(
            truth_binary, smoothed, threshold
        )
        auroc, auprc = _safe_auc(truth_binary, smoothed)
        matches.extend(
            {"record": rel_path, "subject": subject, **item}
            for item in detection["matches"]
        )
        record_false_events = [
            {
                "record": rel_path,
                "subject": subject,
                "start": event["start"],
                "stop": event["stop"],
                "duration_seconds": round(
                    float(event["stop"]) - float(event["start"]), 3
                ),
            }
            for event in detection["false_events"]
        ]
        false_alarm_events.extend(record_false_events)
        record_delays = detection["delays"]
        delays.extend(record_delays)

        hours = float(info["duration_seconds"]) / 3600.0
        detected = len(record_delays)
        stats = _event_stats(
            hours=hours,
            seizures=len(seizures),
            detected=detected,
            predicted_events=len(events),
            false_alarms=len(record_false_events),
        )
        record_entry = {
            "record": rel_path,
            "subject": subject,
            "hours": stats["hours"],
            "windows": int(len(truth_binary)),
            "seizure_windows": int(truth_binary.sum()),
            "background_windows": int(len(truth_binary) - truth_binary.sum()),
            "seizures": stats["seizures"],
            "detected": stats["detected"],
            "event_sensitivity": stats["sensitivity"],
            "predicted_events": stats["predicted_events"],
            "false_alarms": stats["false_alarms"],
            "false_alarms_per_hour": stats["false_alarms_per_hour"],
            "event_precision": stats["precision"],
            "event_f1": stats["f1"],
            "detection_delay_seconds": _delay_stats(record_delays),
            "window_true_positive": counts["true_positive"],
            "window_false_positive": counts["false_positive"],
            "window_false_negative": counts["false_negative"],
            "window_true_negative": counts["true_negative"],
            "window_precision": counts["precision"],
            "window_recall": counts["sensitivity"],
            "window_specificity": counts["specificity"],
            "window_f1": counts["f1"],
            "window_accuracy": counts["accuracy"],
            "window_auroc": auroc,
            "window_auprc": auprc,
        }
        per_recording.append(record_entry)

        state = subject_state.setdefault(
            subject,
            {
                "records": 0,
                "hours": 0.0,
                "seizures": 0,
                "detected": 0,
                "predicted_events": 0,
                "false_alarms": 0,
                "truth": [],
                "scores": [],
                "delays": [],
            },
        )
        state["records"] += 1
        state["hours"] += hours
        state["seizures"] += len(seizures)
        state["detected"] += detected
        state["predicted_events"] += len(events)
        state["false_alarms"] += len(record_false_events)
        state["truth"].append(truth_binary)
        state["scores"].append(smoothed)
        state["delays"].extend(record_delays)

        truth_blocks.append(truth_binary)
        score_blocks.append(smoothed)
        for index in range(len(truth_binary)):
            probability = round(float(smoothed[index]), 6)
            onset = round(float(onsets[index]), 3)
            end = round(float(onsets[index] + corpus.window_seconds), 3)
            if truth_binary[index] == 0:
                item = (probability, onset, rel_path, subject, end)
                if len(background_heaps) < MAX_ERROR_WINDOWS:
                    heapq.heappush(background_heaps, item)
                elif probability > background_heaps[0][0]:
                    heapq.heapreplace(background_heaps, item)
            else:
                item = (-probability, onset, rel_path, subject, end)
                if len(seizure_heaps) < MAX_ERROR_WINDOWS:
                    heapq.heappush(seizure_heaps, item)
                elif -probability > seizure_heaps[0][0]:
                    heapq.heapreplace(seizure_heaps, item)

    if not truth_blocks:
        raise ValueError(f"No window could be scored for the {partition} partition.")

    all_truth = np.concatenate(truth_blocks).astype(int)
    all_scores = np.concatenate(score_blocks).astype(np.float64)
    aggregate_counts = metric_functions.binary_threshold_summary(
        all_truth, all_scores, threshold
    )
    auroc, auprc = _safe_auc(all_truth, all_scores)
    roc_curve, pr_curve = _safe_curves(all_truth, all_scores)
    total_hours = sum(item["hours"] for item in per_recording)
    total_seizures = sum(item["seizures"] for item in per_recording)
    total_detected = sum(item["detected"] for item in per_recording)
    total_predicted = sum(item["predicted_events"] for item in per_recording)
    total_false = sum(item["false_alarms"] for item in per_recording)
    aggregate_events = _event_stats(
        hours=total_hours,
        seizures=total_seizures,
        detected=total_detected,
        predicted_events=total_predicted,
        false_alarms=total_false,
    )

    per_subject: list[dict[str, Any]] = []
    for subject in sorted(subject_state):
        state = subject_state[subject]
        stats = _event_stats(
            hours=float(state["hours"]),
            seizures=int(state["seizures"]),
            detected=int(state["detected"]),
            predicted_events=int(state["predicted_events"]),
            false_alarms=int(state["false_alarms"]),
        )
        subject_truth = np.concatenate(state["truth"]).astype(int)
        subject_scores = np.concatenate(state["scores"]).astype(np.float64)
        subject_counts = metric_functions.binary_threshold_summary(
            subject_truth, subject_scores, threshold
        )
        subject_auroc, subject_auprc = _safe_auc(subject_truth, subject_scores)
        per_subject.append(
            {
                "subject": subject,
                "records": int(state["records"]),
                **stats,
                "detection_delay_seconds": _delay_stats(state["delays"]),
                "windows": int(len(subject_truth)),
                "seizure_windows": int(subject_truth.sum()),
                "background_windows": int(len(subject_truth) - subject_truth.sum()),
                "window_true_positive": subject_counts["true_positive"],
                "window_false_positive": subject_counts["false_positive"],
                "window_false_negative": subject_counts["false_negative"],
                "window_true_negative": subject_counts["true_negative"],
                "window_precision": subject_counts["precision"],
                "window_recall": subject_counts["sensitivity"],
                "window_specificity": subject_counts["specificity"],
                "window_f1": subject_counts["f1"],
                "window_accuracy": subject_counts["accuracy"],
                "window_auroc": subject_auroc,
                "window_auprc": subject_auprc,
            }
        )

    background_candidates = [
        {
            "record": record,
            "subject": subject,
            "onset": onset,
            "end": end,
            "probability": probability,
            "label": "background",
        }
        for probability, onset, record, subject, end in sorted(
            background_heaps, key=lambda item: item[0], reverse=True
        )
    ]
    seizure_candidates = [
        {
            "record": record,
            "subject": subject,
            "onset": onset,
            "end": end,
            "probability": -negative_probability,
            "label": "seizure",
        }
        for negative_probability, onset, record, subject, end in sorted(
            seizure_heaps, key=lambda item: item[0], reverse=True
        )
    ]
    processing_seconds = round(time.perf_counter() - started, 4)
    window_intervals = _window_intervals(
        all_truth, all_scores, threshold, n_boot=n_boot, seed=bootstrap_seed
    )
    event_intervals = _event_intervals(
        per_recording, n_boot=n_boot, seed=bootstrap_seed
    )

    headline = {
        "auroc": auroc,
        "auprc": auprc,
        "specificity": aggregate_counts["specificity"],
        "precision": aggregate_counts["precision"],
        "recall": aggregate_counts["sensitivity"],
        "f1": aggregate_counts["f1"],
        "accuracy": aggregate_counts["accuracy"],
        "balanced_accuracy": aggregate_counts["balanced_accuracy"],
        "event_sensitivity": aggregate_events["sensitivity"],
        "event_precision": aggregate_events["precision"],
        "event_f1": aggregate_events["f1"],
        "false_alarms": aggregate_events["false_alarms"],
        "false_alarms_per_hour": aggregate_events["false_alarms_per_hour"],
        "processing_seconds": processing_seconds,
    }
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "partition": partition,
        "model": {
            "name": model_name,
            "version": model_version,
            "architecture": architecture,
            "type": model_type,
        },
        "training": {
            "config": config,
            "seed": config.get("seed"),
            "split_seed": config.get("split_seed", split.get("seed")),
        },
        "threshold": threshold,
        "temperature": temperature,
        "event_config": {
            "smooth_windows": event_config.smooth_windows,
            "min_event_seconds": event_config.min_event_seconds,
            "merge_gap_seconds": event_config.merge_gap_seconds,
        },
        "feature_spec": {
            "window_seconds": corpus.window_seconds,
            "stride_seconds": corpus.stride_seconds,
            "sampling_rate": float(corpus.sampling_rate),
            "channels": list(corpus.channels),
            "bands": list(corpus.bands),
        },
        "split": {
            "seed": split.get("seed"),
            "cases": {
                key: list(value) for key, value in (split.get("cases") or {}).items()
            },
        },
        "processing_seconds": processing_seconds,
        "headline": headline,
        "confidence_intervals": {
            "method": (
                "95% percentile bootstrap. Window metrics resample test windows "
                f"({n_boot} resamples, fixed seed {bootstrap_seed}). Event metrics "
                f"resample test records ({n_boot} resamples, fixed seed {bootstrap_seed})."
            ),
            "n_boot": int(n_boot),
            "seed": int(bootstrap_seed),
            "window_metrics": window_intervals,
            "event_metrics": event_intervals,
        },
        "window_metrics": {
            "samples": int(len(all_truth)),
            "positives": int(all_truth.sum()),
            "negatives": int(len(all_truth) - all_truth.sum()),
            "true_positive": aggregate_counts["true_positive"],
            "false_positive": aggregate_counts["false_positive"],
            "false_negative": aggregate_counts["false_negative"],
            "true_negative": aggregate_counts["true_negative"],
            "confusion_matrix": [
                [aggregate_counts["true_negative"], aggregate_counts["false_positive"]],
                [aggregate_counts["false_negative"], aggregate_counts["true_positive"]],
            ],
            "confusion_labels": ["background", "seizure"],
            "threshold": threshold,
            "auroc": auroc,
            "auprc": auprc,
            "sensitivity": aggregate_counts["sensitivity"],
            "specificity": aggregate_counts["specificity"],
            "precision": aggregate_counts["precision"],
            "f1": aggregate_counts["f1"],
            "accuracy": aggregate_counts["accuracy"],
            "balanced_accuracy": aggregate_counts["balanced_accuracy"],
            "roc_curve": roc_curve,
            "precision_recall_curve": pr_curve,
        },
        "event_metrics": {
            **aggregate_events,
            "detection_delay_seconds": _delay_stats(delays),
            "matches": matches,
        },
        "calibration": {
            "method": (
                "Equal-width probability bins on window probabilities from the "
                f"{partition} partition after the saved temperature scaling "
                "(fitted on validation only); mean predicted probability against "
                "the observed seizure fraction."
            ),
            "bin_count": CALIBRATION_BINS,
            **calibration_report,
        },
        "per_subject": per_subject,
        "per_recording": per_recording,
        "error_analysis": {
            "missed_seizures": [item for item in matches if not item["detected"]],
            "false_alarm_count": len(false_alarm_events),
            "false_alarm_events": false_alarm_events,
            "highest_probability_background_windows": background_candidates[
                :MAX_ERROR_WINDOWS
            ],
            "lowest_probability_seizure_windows": seizure_candidates[
                :MAX_ERROR_WINDOWS
            ],
        },
    }
    if progress:
        progress(
            f"{model_name}: AUROC {auroc}, AUPRC {auprc}, event sensitivity "
            f"{aggregate_events['sensitivity']}, false alarms/hour "
            f"{aggregate_events['false_alarms_per_hour']}, "
            f"{processing_seconds:.2f} s"
        )
    return payload


def store_evaluation(
    db: Session,
    payload: dict[str, Any],
    *,
    model_name: str,
    model_version: str,
    architecture: str = ARCHITECTURE,
    dataset: str = "chbmit",
    partition: str = "test",
    seed: int | None = None,
    split_seed: int | None = None,
) -> ResearchEvaluation:
    """Write one evaluation payload to the database."""
    row = ResearchEvaluation(
        model_name=model_name,
        model_version=model_version,
        architecture=architecture,
        dataset=dataset,
        partition=partition,
        seed=seed,
        split_seed=split_seed,
        threshold=float(payload["threshold"]),
        processing_seconds=float(payload.get("processing_seconds", 0.0)),
        metrics=json.dumps(payload),
    )
    db.add(row)
    db.flush()
    db.add(
        AuditLog(
            action="research.evaluation",
            resource_id=row.id,
            detail=(
                f"{model_name} v{model_version} on {dataset} {partition} "
                f"(AUROC {payload['headline'].get('auroc')})"
            ),
        )
    )
    db.commit()
    db.refresh(row)
    return row


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate seizure checkpoints and write metrics to the database."
    )
    parser.add_argument("--features", default="data/features/chbmit")
    parser.add_argument(
        "--model-dir",
        action="append",
        required=True,
        help="Checkpoint folder under the model directory; repeat or use commas.",
    )
    parser.add_argument(
        "--model-name",
        action="append",
        default=[],
        help="Display name for each model folder; repeat or use commas.",
    )
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--dataset", default="chbmit")
    parser.add_argument("--partition", default="test")
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    args = parser.parse_args(argv)

    model_dirs = [
        item for value in args.model_dir for item in _parse_csv(value)
    ]
    names = [item for value in args.model_name for item in _parse_csv(value)]
    if names and len(names) != len(model_dirs):
        print(
            "error: give one --model-name for every --model-dir.",
            file=sys.stderr,
        )
        return 2
    if not names:
        names = [folder.replace("/", "-").replace("\\", "-") for folder in model_dirs]

    model_root = settings.resolve(settings.model_dir).resolve()
    init_db()
    failures = 0
    for model_dir, model_name in zip(model_dirs, names, strict=True):
        try:
            folder = (model_root / model_dir).resolve()
            folder.relative_to(model_root)
            checkpoint_path = folder / "model.pt"
            payload = evaluate_model(
                Path(args.features),
                checkpoint_path,
                model_name=model_name,
                model_version=args.version,
                dataset=args.dataset,
                partition=args.partition,
                n_boot=args.bootstrap,
                bootstrap_seed=args.bootstrap_seed,
                progress=print,
            )
            training = payload.get("training") or {}
            split = payload.get("split") or {}
            with session_scope() as db:
                row = store_evaluation(
                    db,
                    payload,
                    model_name=model_name,
                    model_version=args.version,
                    architecture=payload["model"]["architecture"],
                    dataset=args.dataset,
                    partition=args.partition,
                    seed=training.get("seed"),
                    split_seed=training.get("split_seed", split.get("seed")),
                )
            print(f"stored evaluation {row.id} for {model_name}")
        except (ValueError, FileNotFoundError, OSError) as exc:
            failures += 1
            print(f"error: {model_name}: {exc}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
