"""Inference on stored EDF recordings with a registered seizure checkpoint.

The pipeline repeats the feature export used for training:

1. Read the stored recording read-only (EDF/EDF+ at 256 Hz).
2. Pick the model channels by name (case-insensitive). Extra channels are
   ignored. Missing channels stop the analysis.
3. Filter the recording: 0.5-45 Hz band-pass and a 60 Hz notch.
4. Cut windows (2 s long, 1 s stride). Reject windows that fail the artifact
   rule saved with the model (flat channel or high peak-to-peak amplitude).
5. For each kept window compute Welch band powers for the 5 bands on the 2 s
   window and on the 8 s context window, log1p transform, normalise per
   recording with the saved mode, then apply the training scaler.
6. Score each window with the checkpoint and its saved temperature, smooth
   the probabilities, and turn them into candidate events with the saved
   event configuration.

There is no seizure guard at inference: the whole recording is scored.
Checkpoints saved before the feature upgrade have no feature settings; they
use the original 2 s band powers only, with no artifact rejection, no
per-recording normalisation and temperature 1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.ml import baseline, calibration, features, seizure
from app.ml import seizure_features as feature_lib
from app.processing import engine
from app.quality import signal_quality


class InferenceError(Exception):
    """A recording cannot be scored with the chosen model."""


def _channel_key(name: str) -> str:
    return str(name).strip().upper()


def check_supported(
    file_format: str | None,
    sampling_frequency: float | None,
    channel_names: list[str],
    entry: dict[str, Any],
    *,
    duration_seconds: float | None = None,
    channel_sampling_frequencies: dict[str, float | None] | None = None,
) -> None:
    """Early compatibility check using stored recording metadata."""
    report = compatibility_report(
        file_format,
        sampling_frequency,
        channel_names,
        entry,
        duration_seconds=duration_seconds,
        channel_sampling_frequencies=channel_sampling_frequencies,
    )
    if report["blocking_reasons"]:
        raise InferenceError(report["blocking_reasons"][0])


def compatibility_report(
    file_format: str | None,
    sampling_frequency: float | None,
    channel_names: list[str],
    entry: dict[str, Any],
    *,
    duration_seconds: float | None = None,
    channel_sampling_frequencies: dict[str, float | None] | None = None,
    recording_warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Describe exact model compatibility without modifying or coercing data."""
    fmt = str(file_format or "").upper()
    spec = entry["feature_spec"]
    expected_rate = float(spec["sampling_rate"])
    expected_channels = [str(name) for name in entry["channels"]]
    available = {_channel_key(name) for name in channel_names}
    missing = [
        name for name in expected_channels if _channel_key(name) not in available
    ]
    used = {_channel_key(name) for name in expected_channels}
    ignored = [name for name in channel_names if _channel_key(name) not in used]
    blocking_reasons: list[str] = []
    warnings = list(recording_warnings or [])

    if not fmt.startswith("EDF"):
        blocking_reasons.append(
            "Inference needs an EDF or EDF+ recording. CSV files have no known signal unit."
        )
    if sampling_frequency is None or not np.isclose(
        float(sampling_frequency or 0.0), expected_rate, atol=1e-3
    ):
        blocking_reasons.append(
            f"The model needs a recording at {expected_rate:g} Hz. "
            f"This recording has {sampling_frequency} Hz."
        )
    if missing:
        blocking_reasons.append(
            "The recording is missing model channels: " + ", ".join(missing) + "."
        )
    channel_rates = {
        _channel_key(name): rate
        for name, rate in (channel_sampling_frequencies or {}).items()
    }
    mismatched_rates = [
        f"{name} ({channel_rates[_channel_key(name)]:g} Hz)"
        for name in expected_channels
        if channel_rates.get(_channel_key(name)) is not None
        and not np.isclose(
            float(channel_rates[_channel_key(name)]), expected_rate, atol=1e-3
        )
    ]
    if mismatched_rates:
        blocking_reasons.append(
            "Model channels must each be sampled at "
            f"{expected_rate:g} Hz; mismatched channels: "
            + ", ".join(mismatched_rates)
            + ". Automatic resampling is not enabled."
        )
    window_seconds = float(spec["window_seconds"])
    if duration_seconds is not None and duration_seconds < window_seconds:
        blocking_reasons.append(
            f"The recording must be at least {window_seconds:g} seconds long "
            "to produce one model window."
        )
    if ignored:
        warnings.append(
            "Channels not used by this model will be ignored: "
            + ", ".join(ignored)
            + "."
        )

    return {
        "model_name": str(entry.get("model_name") or ""),
        "model_version": str(entry.get("version") or ""),
        "compatible": not blocking_reasons,
        "sampling_frequency": sampling_frequency,
        "required_sampling_frequency": expected_rate,
        "required_channels": expected_channels,
        "missing_channels": missing,
        "ignored_channels": ignored,
        "blocking_reasons": blocking_reasons,
        "warnings": warnings,
        "transformations_applied": [],
        "note": "No channel mapping or resampling is applied automatically.",
    }


def predict_recording(
    recording_path: Path,
    entry: dict[str, Any],
    *,
    model_root: Path,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Score one stored EDF recording and return candidate events and a summary."""
    spec = entry["feature_spec"]
    channels = [str(name) for name in entry["channels"]]
    threshold = float(entry["threshold"])
    sampling_rate = float(spec["sampling_rate"])
    window_seconds = float(spec["window_seconds"])
    stride_seconds = float(spec["stride_seconds"])
    event_cfg = seizure.EventConfig(**entry["event_config"])
    legacy_features = (
        "normalisation" not in spec and "context_seconds" not in spec
    )
    normalisation = "none" if legacy_features else str(spec.get("normalisation", "none"))
    context_seconds = float(spec.get("context_seconds", window_seconds))
    if legacy_features:
        flat_std_uv = 0.0
        ptp_limit_uv = float("inf")
    else:
        flat_value = spec.get("artifact_flat_std_uv")
        ptp_value = spec.get("artifact_ptp_limit_uv")
        flat_std_uv = float(flat_value) if flat_value is not None else 0.05
        ptp_limit_uv = float(ptp_value) if ptp_value is not None else float("inf")
    feature_settings = feature_lib.SeizureFeatureConfig(
        window_seconds=window_seconds,
        context_seconds=context_seconds,
        normalisation=normalisation,
        flat_std_uv=flat_std_uv,
        ptp_limit_uv=ptp_limit_uv,
    )

    path = Path(recording_path)
    if not path.is_file():
        raise InferenceError("The stored signal file is missing from disk.")
    try:
        signal = engine.load_signal(path, path.suffix.lower(), sampling_rate, None)
    except Exception as exc:
        raise InferenceError(f"The recording could not be read: {exc}") from exc

    check_supported("EDF", signal.sampling_frequency, signal.channel_names, entry)
    lookup: dict[str, int] = {}
    for index, name in enumerate(signal.channel_names):
        lookup.setdefault(_channel_key(name), index)
    indices = [lookup[_channel_key(name)] for name in channels]
    data = np.ascontiguousarray(signal.data[indices], dtype=np.float32)

    filter_cfg = features.EpochConfig(
        epoch_seconds=window_seconds,
        offset_seconds=0.0,
        low_cut=float(spec["low_cut"]),
        high_cut=float(spec["high_cut"]),
        notch_freq=spec.get("notch_freq"),
    )
    try:
        filtered = features.filter_signal(data, signal.sampling_frequency, filter_cfg)
    except Exception as exc:
        raise InferenceError(f"The signal could not be filtered: {exc}") from exc
    if progress:
        progress(f"filtered {data.shape[1]} samples on {len(channels)} channels")

    power_cache = feature_lib.BandPowerCache(filtered, signal.sampling_frequency)
    sample_count = filtered.shape[1]
    window_samples = int(round(window_seconds * signal.sampling_frequency))
    if sample_count < window_samples:
        raise InferenceError(
            f"The recording is shorter than one {window_seconds:g} s window."
        )
    duration = sample_count / signal.sampling_frequency
    onsets = np.arange(0.0, duration - window_seconds + 1e-9, stride_seconds)
    rows: list[np.ndarray] = []
    times: list[float] = []
    window_checks: list[dict[str, Any]] = []
    rejected_reasons = {reason: 0 for reason in feature_lib.ARTIFACT_REASONS}
    for onset in onsets:
        start = int(round(float(onset) * signal.sampling_frequency))
        end = start + window_samples
        if end > sample_count:
            break
        epoch = filtered[:, start:end]
        reason = feature_lib.window_artifact_reason(epoch, feature_settings)
        if reason is not None:
            rejected_reasons[reason] += 1
            continue
        rows.append(
            feature_lib.window_features(
                filtered,
                signal.sampling_frequency,
                start,
                window_samples,
                feature_settings,
                cache=power_cache,
            )
        )
        window_checks.append(signal_quality.check_window(data[:, start:end], channels))
        times.append(round(float(onset), 6))
    if not rows:
        if any(rejected_reasons.values()):
            raise InferenceError(
                "No clean window could be cut from the recording: every window "
                "failed the artifact rule (flat channel or high amplitude)."
            )
        raise InferenceError("No full window could be cut from the recording.")
    onset_array = np.asarray(times, dtype=np.float64)
    matrix = feature_lib.prepare_feature_matrix(
        np.stack(rows).astype(np.float32),
        np.asarray(["recording"] * len(rows)),
        feature_settings.normalisation,
    )

    checkpoint_path = (Path(model_root) / entry["checkpoint_location"]).resolve()
    try:
        checkpoint_path.relative_to(Path(model_root).resolve())
    except ValueError:
        raise InferenceError("The checkpoint path is outside the model directory.") from None
    if not checkpoint_path.is_file():
        raise InferenceError(
            f"The model checkpoint is missing: {entry['checkpoint_location']}."
        )
    try:
        model, checkpoint = seizure.load_checkpoint(checkpoint_path)
        expected_features = int(np.prod(checkpoint.get("input_shape", [])))
        if expected_features and matrix.shape[1] != expected_features:
            raise ValueError(
                f"checkpoint expects {expected_features} features per window but "
                f"the saved feature settings produced {matrix.shape[1]}"
            )
        temperature = float(checkpoint.get("temperature", 1.0))
        probability = seizure.predict_seizure_probability(
            model,
            matrix,
            checkpoint["feature_mean"],
            checkpoint["feature_std"],
            temperature,
        )
    except Exception as exc:
        raise InferenceError(f"The model could not score these windows: {exc}") from exc
    if progress:
        progress(f"scored {len(times)} windows")

    # Linear attribution: difference between the seizure and background weight
    # for each scaled feature, summed over the 5 bands of each channel.
    delta: np.ndarray | None = None
    scaled_matrix: np.ndarray | None = None
    weights = getattr(model, "weight", None)
    if weights is not None and tuple(weights.shape) == (2, matrix.shape[1]):
        weight_array = weights.detach().numpy().astype(np.float64)
        delta = weight_array[1] - weight_array[0]
        scaled_matrix = baseline.apply_scaler(
            matrix, checkpoint["feature_mean"], checkpoint["feature_std"]
        ).astype(np.float64)

    smoothed = seizure.smooth_probabilities(
        onset_array, probability, event_cfg.smooth_windows, stride_seconds=stride_seconds
    )
    span_events = seizure.merge_positive_events(
        onset_array, smoothed, threshold, window_seconds, event_cfg
    )
    events: list[dict[str, Any]] = []
    for start, stop in span_events:
        inside_index = np.flatnonzero(
            (onset_array >= start - 1e-9) & (onset_array < stop - 1e-9)
        )
        best_index = (
            int(inside_index[np.argmax(smoothed[inside_index])])
            if inside_index.size
            else int(np.argmax(smoothed))
        )
        score = float(smoothed[best_index])
        channels_attr: list[dict[str, Any]] | None = None
        if delta is not None and scaled_matrix is not None:
            per_feature = delta * scaled_matrix[best_index]
            per_channel = per_feature.reshape(len(channels), -1).sum(axis=1)
            order = np.argsort(per_channel)[::-1]
            positive = [
                (channels[index], float(per_channel[index]))
                for index in order
                if per_channel[index] > 0
            ][:5]
            total = sum(value for _, value in positive)
            channels_attr = [
                {
                    "channel": name,
                    "contribution": round(value, 4),
                    "share": round(value / total, 4) if total > 0 else 0.0,
                }
                for name, value in positive
            ]
        events.append(
            {
                "start_time": round(float(start), 3),
                "end_time": round(float(stop), 3),
                "predicted_class": "seizure",
                "model_score": round(score, 6),
                "uncertainty": round(calibration.binary_entropy(score), 6),
                "relevant_channels": channels_attr,
            }
        )

    windows = [
        {
            "onset": round(float(onset), 6),
            "end": round(float(onset) + window_seconds, 6),
            "probability": round(float(raw_probability), 6),
            "smoothed_probability": round(float(smoothed_probability), 6),
            "positive": bool(smoothed_probability >= threshold),
        }
        for onset, raw_probability, smoothed_probability in zip(
            onset_array, probability, smoothed, strict=True
        )
    ]

    quality = signal_quality.summarise_windows(window_checks, channels)
    hours = duration / 3600.0
    summary = {
        "threshold": threshold,
        "event_config": entry["event_config"],
        "windows_scored": len(times),
        "positive_windows": int(np.count_nonzero(smoothed >= threshold)),
        "max_smoothed_probability": round(float(smoothed.max()), 6),
        "mean_smoothed_probability": round(float(smoothed.mean()), 6),
        "event_count": len(events),
        "duration_seconds": round(duration, 3),
        "hours": round(hours, 6),
        "events_per_hour": round(len(events) / hours, 3) if hours > 0 else None,
        "uncertainty_method": (
            "Scaled binary entropy of the smoothed seizure probability at the "
            "event peak: 0 is a firm score, 1 is a score at 0.5."
        ),
        "attribution_method": (
            "Linear contribution of scaled window features: (seizure weight - "
            "background weight) x scaled band power, summed over the bands of "
            "each channel at the event peak window. Top 5 positive channels."
            if delta is not None
            else "Not available for this model: channel attribution needs a "
            "linear band-power checkpoint."
        ),
        "temperature": round(float(temperature), 6),
        "context_seconds": feature_settings.context_seconds,
        "normalisation": feature_settings.normalisation,
        "artifact_windows": int(sum(rejected_reasons.values())),
        "artifact_reasons": rejected_reasons,
        "quality": quality,
    }
    return {
        "events": events,
        "summary": summary,
        "channels_used": channels,
        "windows": windows,
    }
