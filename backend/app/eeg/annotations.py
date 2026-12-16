"""Read expert annotations from a stored EDF+ file and compare them with events.

The stored file is opened read-only. CSV files carry no annotation channel, so
they return an empty list.

Event-level comparison rule: an AI candidate event matches an annotation when
their time intervals overlap by more than ``min_overlap_seconds``, the overlap
covers at least ``min_annotation_coverage`` of the annotation and at least
``min_event_coverage`` of the event. With ``match_mode='any'`` one interval can
match several intervals on the other side. With ``match_mode='one_to_one'``
each event and annotation can be used by one match only; pairs are taken in
order of largest overlap first.

Window-level comparison rule: a window is expert-positive when its overlap with
one or more annotations covers at least ``window_overlap_fraction`` of the
window (with positive overlap). A window is AI-positive when its smoothed
seizure probability reaches the analysis threshold.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mne

from app.eeg.loader import EegReadError

mne.set_log_level("ERROR")


def read_annotations(path: Path, extension: str) -> list[dict[str, Any]]:
    """Return expert annotations sorted by onset. Empty list when none exist."""
    if extension.lower() != ".edf":
        return []
    try:
        annotations = mne.read_annotations(Path(path))
    except Exception as exc:  # MNE raises several unrelated types
        raise EegReadError(f"Annotations could not be read: {exc}") from exc
    items = [
        {
            "onset": round(float(onset), 6),
            "duration": round(float(duration), 6),
            "end": round(float(onset) + float(duration), 6),
            "description": str(description),
        }
        for onset, duration, description in zip(
            annotations.onset,
            annotations.duration,
            annotations.description,
            strict=True,
        )
    ]
    return sorted(items, key=lambda item: (item["onset"], item["end"]))


MATCH_MODES = ("any", "one_to_one")


def _coverage_text(clamped: float) -> str:
    return f"{clamped * 100:g}%"


def event_rule_text(
    *,
    min_overlap_seconds: float,
    min_annotation_coverage: float,
    min_event_coverage: float,
    match_mode: str,
) -> str:
    """Human-readable description of the active event-level matching rule."""
    base = (
        "Event-level rule: an AI candidate event matches an expert annotation "
        "when their time intervals overlap by more than "
        f"{min_overlap_seconds:g} s, the overlap covers at least "
        f"{_coverage_text(min_annotation_coverage)} of the annotation and at "
        f"least {_coverage_text(min_event_coverage)} of the event."
    )
    if match_mode == "one_to_one":
        return base + (
            " Match mode one-to-one: each event and each annotation can be "
            "used by one match only, chosen by largest overlap first."
        )
    return base + (
        " Match mode any: one interval can match several intervals on the "
        "other side."
    )


def compare_intervals(
    events: Sequence[dict[str, Any]],
    annotations: Sequence[dict[str, Any]],
    *,
    min_overlap_seconds: float = 0.0,
    min_annotation_coverage: float = 0.0,
    min_event_coverage: float = 0.0,
    match_mode: str = "any",
) -> dict[str, Any]:
    """Match AI candidate events with expert annotations by time overlap."""
    if min_overlap_seconds < 0:
        raise ValueError("min_overlap_seconds must not be negative.")
    if not 0.0 <= min_annotation_coverage <= 1.0:
        raise ValueError("min_annotation_coverage must be between 0 and 1.")
    if not 0.0 <= min_event_coverage <= 1.0:
        raise ValueError("min_event_coverage must be between 0 and 1.")
    if match_mode not in MATCH_MODES:
        raise ValueError(f"match_mode must be one of: {', '.join(MATCH_MODES)}.")

    candidates: list[dict[str, Any]] = []
    for event_index, event in enumerate(events):
        event_start = float(event["start_time"])
        event_end = float(event["end_time"])
        event_duration = max(0.0, event_end - event_start)
        for annotation_index, annotation in enumerate(annotations):
            ann_start = float(annotation["onset"])
            ann_end = float(annotation["end"])
            ann_duration = max(0.0, ann_end - ann_start)
            overlap = min(event_end, ann_end) - max(event_start, ann_start)
            if overlap <= min_overlap_seconds + 1e-9:
                continue
            ann_coverage = overlap / ann_duration if ann_duration > 0 else 0.0
            event_coverage = overlap / event_duration if event_duration > 0 else 0.0
            if ann_coverage + 1e-12 < min_annotation_coverage:
                continue
            if event_coverage + 1e-12 < min_event_coverage:
                continue
            candidates.append(
                {
                    "event_index": event_index,
                    "annotation_index": annotation_index,
                    "overlap_seconds": round(overlap, 6),
                    "annotation_coverage": round(ann_coverage, 6),
                    "event_coverage": round(event_coverage, 6),
                    "event_start": event_start,
                    "event_end": event_end,
                    "annotation_onset": ann_start,
                    "annotation_end": ann_end,
                    "description": annotation.get("description", ""),
                }
            )

    if match_mode == "one_to_one":
        chosen: list[dict[str, Any]] = []
        used_events: set[int] = set()
        used_annotations: set[int] = set()
        ordered = sorted(
            candidates,
            key=lambda item: (
                -item["overlap_seconds"],
                item["event_start"],
                item["annotation_onset"],
                item["event_index"],
                item["annotation_index"],
            ),
        )
        for candidate in ordered:
            event_index = candidate["event_index"]
            annotation_index = candidate["annotation_index"]
            if event_index in used_events or annotation_index in used_annotations:
                continue
            used_events.add(event_index)
            used_annotations.add(annotation_index)
            chosen.append(candidate)
        matches = sorted(
            chosen, key=lambda item: (item["event_index"], item["annotation_index"])
        )
    else:
        matches = candidates

    matched_events = {match["event_index"] for match in matches}
    matched_annotations = {match["annotation_index"] for match in matches}
    return {
        "rule": event_rule_text(
            min_overlap_seconds=min_overlap_seconds,
            min_annotation_coverage=min_annotation_coverage,
            min_event_coverage=min_event_coverage,
            match_mode=match_mode,
        ),
        "match_mode": match_mode,
        "min_overlap_seconds": min_overlap_seconds,
        "min_annotation_coverage": min_annotation_coverage,
        "min_event_coverage": min_event_coverage,
        "matches": matches,
        "missed_annotations": [
            annotation
            for index, annotation in enumerate(annotations)
            if index not in matched_annotations
        ],
        "extra_events": [
            event for index, event in enumerate(events) if index not in matched_events
        ],
        "summary": {
            "annotations": len(annotations),
            "events": len(events),
            "matched_annotations": len(matched_annotations),
            "missed_annotations": len(annotations) - len(matched_annotations),
            "matched_events": len(matched_events),
            "extra_events": len(events) - len(matched_events),
        },
    }


def _ratio(numerator: float, denominator: float) -> float | None:
    if denominator <= 0:
        return None
    return round(float(numerator) / float(denominator), 6)


def window_rule_text(
    window_overlap_fraction: float, threshold: float | None
) -> str:
    """Human-readable description of the active window-level rule."""
    if window_overlap_fraction <= 0:
        cover = "any positive overlap with one or more expert annotations"
    else:
        cover = (
            "overlap with one or more expert annotations that covers at least "
            f"{_coverage_text(window_overlap_fraction)} of the window"
        )
    if threshold is None:
        ai_rule = (
            "A window is AI-positive when its smoothed seizure probability "
            "reaches the analysis threshold."
        )
    else:
        ai_rule = (
            "A window is AI-positive when its smoothed seizure probability is "
            f"at least the analysis threshold ({threshold:g})."
        )
    return (
        "Window-level rule: a window is expert-positive when it has "
        f"{cover}. {ai_rule}"
    )


def compare_windows(
    windows: Sequence[dict[str, Any]],
    annotations: Sequence[dict[str, Any]],
    *,
    threshold: float,
    window_overlap_fraction: float = 0.5,
) -> dict[str, Any]:
    """Compare AI-positive windows with expert-positive windows."""
    if not 0.0 <= window_overlap_fraction <= 1.0:
        raise ValueError("window_overlap_fraction must be between 0 and 1.")
    true_positive = 0
    false_positive = 0
    false_negative = 0
    true_negative = 0
    expert_positive = 0
    predicted_positive = 0
    for window in windows:
        start = float(window["onset"])
        end = float(window["end"])
        duration = max(0.0, end - start)
        expert = False
        if duration > 0:
            for annotation in annotations:
                overlap = min(end, float(annotation["end"])) - max(
                    start, float(annotation["onset"])
                )
                if overlap <= 1e-9:
                    continue
                if overlap / duration + 1e-9 >= window_overlap_fraction:
                    expert = True
                    break
        smoothed = float(window.get("smoothed_probability", window["probability"]))
        predicted = smoothed >= float(threshold)
        if expert:
            expert_positive += 1
        if predicted:
            predicted_positive += 1
        if expert and predicted:
            true_positive += 1
        elif predicted and not expert:
            false_positive += 1
        elif expert and not predicted:
            false_negative += 1
        else:
            true_negative += 1
    total = len(windows)
    return {
        "available": True,
        "rule": window_rule_text(window_overlap_fraction, float(threshold)),
        "threshold": float(threshold),
        "window_overlap_fraction": window_overlap_fraction,
        "total_windows": total,
        "expert_positive_windows": expert_positive,
        "predicted_positive_windows": predicted_positive,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "sensitivity": _ratio(true_positive, true_positive + false_negative),
        "precision": _ratio(true_positive, true_positive + false_positive),
        "specificity": _ratio(true_negative, true_negative + false_positive),
        "f1": _ratio(
            2 * true_positive,
            2 * true_positive + false_positive + false_negative,
        ),
        "accuracy": _ratio(true_positive + true_negative, total),
        "note": None,
    }


def unavailable_window_comparison(
    *,
    window_overlap_fraction: float = 0.5,
    threshold: float | None = None,
    total_windows: int = 0,
    note: str,
) -> dict[str, Any]:
    """Window comparison result when a comparison cannot be made."""
    return {
        "available": False,
        "rule": window_rule_text(window_overlap_fraction, threshold),
        "threshold": threshold,
        "window_overlap_fraction": window_overlap_fraction,
        "total_windows": total_windows,
        "expert_positive_windows": 0,
        "predicted_positive_windows": 0,
        "true_positive": 0,
        "false_positive": 0,
        "false_negative": 0,
        "true_negative": 0,
        "sensitivity": None,
        "precision": None,
        "specificity": None,
        "f1": None,
        "accuracy": None,
        "note": note,
    }
