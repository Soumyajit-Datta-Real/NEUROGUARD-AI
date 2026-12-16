"""Signal processing engine for stored EEG recordings.

The engine opens the stored file read-only and copies the samples into memory.
Filters, normalisation and segmentation work on that copy only. The stored
file is never written to.

Amplitudes are reported in microvolts for EDF/EDF+ (MNE reads volts) and in the
recording's own values for CSV, where no unit is known.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, welch

from app.eeg.loader import TIME_COLUMN_NAMES
from app.processing.config import BANDS, ProcessingConfig, ProcessingError
from app.quality import signal_quality
from app.schemas.processing import (
    ProcessingConfigResponse,
    SegmentResponse,
    SignalChannelData,
    SignalChannelQuality,
    SignalQualityResponse,
    SignalWindowResponse,
    WindowFeatures,
)

mne.set_log_level("ERROR")

FILTER_ORDER = 4
NOTCH_QUALITY = 30.0
MIN_FILTER_SAMPLES = 64
MAX_RETURNED_WINDOWS = 500


@dataclass(frozen=True)
class SignalData:
    data: np.ndarray  # channels x samples, float32
    channel_names: list[str]
    sampling_frequency: float
    unit: str
    start_seconds: float

    @property
    def duration_seconds(self) -> float:
        return self.data.shape[1] / self.sampling_frequency


def resolve_channels(requested: list[str] | None, available: list[str]) -> list[str]:
    """Return the channels to use. Reject names that are not in the file."""
    if not requested:
        return list(available)
    unique = list(dict.fromkeys(requested))
    missing = [name for name in unique if name not in available]
    if missing:
        raise ProcessingError(
            f"Unknown channel(s): {', '.join(missing)}. "
            f"Available: {', '.join(available)}."
        )
    return unique


def validate_config(config: ProcessingConfig, sampling_frequency: float) -> list[str]:
    """Check the filter settings against this recording. Return warnings."""
    nyquist = sampling_frequency / 2.0
    warnings: list[str] = []

    if config.low_cut < 0 or config.high_cut <= 0:
        raise ProcessingError("Filter cut-offs must be positive numbers.")
    if config.low_cut > 0 and config.low_cut >= config.high_cut:
        raise ProcessingError("The low cut-off must be below the high cut-off.")
    if config.high_cut > nyquist:
        raise ProcessingError(
            f"High cut-off {config.high_cut:g} Hz is above the Nyquist frequency "
            f"({nyquist:g} Hz) of this recording. Use a lower cut-off."
        )
    if config.notch_freq is not None:
        if config.notch_freq >= nyquist:
            raise ProcessingError(
                f"Notch frequency {config.notch_freq:g} Hz is at or above the "
                f"Nyquist frequency ({nyquist:g} Hz) of this recording."
            )
        if config.low_cut > 0 and not (
            config.low_cut <= config.notch_freq <= config.high_cut
        ):
            warnings.append(
                f"The notch at {config.notch_freq:g} Hz is outside the "
                "band-pass range, so the band-pass removes it first."
            )
    if config.low_cut == 0:
        warnings.append("No high-pass filter. Slow drift stays in the signal.")
    return warnings


def load_signal(
    path: Path,
    extension: str,
    sampling_frequency: float,
    channels: list[str] | None,
    *,
    start_seconds: float = 0.0,
    duration_seconds: float | None = None,
) -> SignalData:
    """Read the selected channels, and only the requested time range."""
    if extension == ".edf":
        return _load_edf(path, channels, start_seconds, duration_seconds)
    if extension == ".csv":
        return _load_csv(path, sampling_frequency, channels, start_seconds, duration_seconds)
    raise ProcessingError(f"No signal reader for extension '{extension}'.")


def _load_edf(
    path: Path,
    channels: list[str] | None,
    start_seconds: float,
    duration_seconds: float | None,
) -> SignalData:
    try:
        raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    except Exception as exc:  # MNE raises several unrelated types
        raise ProcessingError(f"The EDF file could not be opened: {exc}") from exc

    sfreq = float(raw.info["sfreq"])
    chosen = resolve_channels(channels, list(raw.ch_names))
    raw.pick(chosen)

    total = int(raw.n_times)
    start_sample = int(round(max(start_seconds, 0.0) * sfreq))
    if start_sample >= total:
        raise ProcessingError(
            f"Start time {start_seconds:g} s is at or beyond the recording "
            f"length ({total / sfreq:.1f} s)."
        )
    end_sample = total
    if duration_seconds is not None:
        end_sample = min(total, start_sample + int(round(duration_seconds * sfreq)))

    raw.crop(
        tmin=start_sample / sfreq,
        tmax=end_sample / sfreq,
        include_tmax=False,
    )
    # MNE returns volts; report microvolts, the usual EEG unit.
    data = (raw.get_data() * 1e6).astype(np.float32)
    return SignalData(
        data=data,
        channel_names=list(raw.ch_names),
        sampling_frequency=sfreq,
        unit="µV",
        start_seconds=start_sample / sfreq,
    )


def _load_csv(
    path: Path,
    sampling_frequency: float,
    channels: list[str] | None,
    start_seconds: float,
    duration_seconds: float | None,
) -> SignalData:
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise ProcessingError(f"The CSV file could not be read: {exc}") from exc

    first = str(frame.columns[0]).strip().lower()
    if first in TIME_COLUMN_NAMES:
        frame = frame.drop(columns=frame.columns[0])

    try:
        values = frame.to_numpy(dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ProcessingError("The CSV file contains non-numeric values.") from exc

    names = [str(name) for name in frame.columns]
    chosen = resolve_channels(channels, names)
    indices = [names.index(name) for name in chosen]
    data = values[:, indices].T

    total = data.shape[1]
    start_sample = int(round(max(start_seconds, 0.0) * sampling_frequency))
    if start_sample >= total:
        raise ProcessingError(
            f"Start time {start_seconds:g} s is at or beyond the recording "
            f"length ({total / sampling_frequency:.1f} s)."
        )
    end_sample = total
    if duration_seconds is not None:
        end_sample = min(
            total, start_sample + int(round(duration_seconds * sampling_frequency))
        )
    return SignalData(
        data=np.ascontiguousarray(data[:, start_sample:end_sample]),
        channel_names=chosen,
        sampling_frequency=sampling_frequency,
        unit="recording units",
        start_seconds=start_sample / sampling_frequency,
    )


def apply_filters(data: np.ndarray, sampling_frequency: float, config: ProcessingConfig) -> np.ndarray:
    """Band-pass and optional notch filter, applied forwards and backwards."""
    if data.shape[1] < MIN_FILTER_SAMPLES:
        raise ProcessingError(
            f"The selected range has {data.shape[1]} samples. Filtering needs "
            f"at least {MIN_FILTER_SAMPLES}. Select a longer range."
        )
    nyquist = sampling_frequency / 2.0
    try:
        if config.low_cut > 0:
            sos = butter(
                FILTER_ORDER,
                [config.low_cut / nyquist, config.high_cut / nyquist],
                btype="bandpass",
                output="sos",
            )
        else:
            sos = butter(
                FILTER_ORDER, config.high_cut / nyquist, btype="lowpass", output="sos"
            )
        filtered = sosfiltfilt(sos, data, axis=1)
        if config.notch_freq is not None:
            b, a = iirnotch(config.notch_freq, NOTCH_QUALITY, fs=sampling_frequency)
            filtered = filtfilt(b, a, filtered, axis=1)
    except ValueError as exc:
        raise ProcessingError(f"The filters could not be applied: {exc}") from exc
    return np.asarray(filtered, dtype=np.float32)


def normalise(data: np.ndarray, mode: str) -> np.ndarray:
    """Divide each channel by its own spread so channels can share a plot."""
    if mode == "none":
        return data
    if mode == "zscore":
        centre = data.mean(axis=1, keepdims=True)
        scale = data.std(axis=1, keepdims=True)
    elif mode == "robust":
        centre = np.median(data, axis=1, keepdims=True)
        q75, q25 = np.percentile(data, [75.0, 25.0], axis=1, keepdims=True)
        scale = (q75 - q25) / 1.349
    else:  # pragma: no cover - the API validates the value first
        raise ProcessingError(f"Unknown normalisation mode '{mode}'.")
    scale = np.where(scale < 1e-12, 1.0, scale)
    return ((data - centre) / scale).astype(np.float32)


def _config_response(config: ProcessingConfig) -> ProcessingConfigResponse:
    return ProcessingConfigResponse(**config.model_dump())


def _window_quality(
    data: np.ndarray, channel_names: list[str], unit: str
) -> SignalQualityResponse:
    """Descriptive quality flags for the displayed raw window."""
    if data.shape[1] < 2:
        items = [
            SignalChannelQuality(name=name, std=0.0, peak_to_peak=0.0, flags=[])
            for name in channel_names
        ]
        return SignalQualityResponse(
            thresholds={
                "flat_std_uv": signal_quality.FLAT_STD_UV,
                "high_ptp_uv": signal_quality.HIGH_PTP_UV,
            },
            channels=items,
            warnings=[],
        )
    std = data.std(axis=1)
    peak_to_peak = np.ptp(data, axis=1)
    items = []
    flagged: list[str] = []
    warnings: list[str] = []
    for name, channel_std, channel_ptp in zip(
        channel_names, std, peak_to_peak, strict=True
    ):
        flags: list[str] = []
        if float(channel_std) < signal_quality.FLAT_STD_UV:
            flags.append("flat")
        if float(channel_ptp) > signal_quality.HIGH_PTP_UV:
            flags.append("high_amplitude")
        if flags:
            flagged.append(name)
            labels = []
            if "flat" in flags:
                labels.append(
                    f"flat (std {float(channel_std):.3f} µV below {signal_quality.FLAT_STD_UV:g} µV)"
                )
            if "high_amplitude" in flags:
                labels.append(
                    f"high amplitude ({float(channel_ptp):.1f} µV peak-to-peak above {signal_quality.HIGH_PTP_UV:g} µV)"
                )
            warnings.append(f"Quality flag on {name}: {'; '.join(labels)}.")
        items.append(
            SignalChannelQuality(
                name=name,
                std=round(float(channel_std), 4),
                peak_to_peak=round(float(channel_ptp), 4),
                flags=flags,
            )
        )
    if unit != "µV" and flagged:
        warnings.append(
            "Quality thresholds assume microvolts. This recording has no unit "
            "metadata, so the flags use the raw values."
        )
    return SignalQualityResponse(
        thresholds={
            "flat_std_uv": signal_quality.FLAT_STD_UV,
            "high_ptp_uv": signal_quality.HIGH_PTP_UV,
        },
        flagged_channels=flagged,
        channels=items,
        warnings=warnings,
    )


def signal_window(
    path: Path,
    extension: str,
    sampling_frequency: float,
    recording_id: str,
    *,
    config: ProcessingConfig,
    start_seconds: float,
    duration_seconds: float,
    channels: list[str] | None,
    max_points: int,
) -> SignalWindowResponse:
    """Return one filtered, normalised and downsampled view for the viewer."""
    warnings = validate_config(config, sampling_frequency)
    signal = load_signal(
        path,
        extension,
        sampling_frequency,
        channels,
        start_seconds=start_seconds,
        duration_seconds=duration_seconds,
    )
    quality = _window_quality(signal.data, signal.channel_names, signal.unit)
    if quality.flagged_channels:
        warnings.append(
            f"Signal quality: {len(quality.flagged_channels)} of "
            f"{len(signal.channel_names)} channels flagged in this view."
        )
    filtered = apply_filters(signal.data, signal.sampling_frequency, config)
    filtered = normalise(filtered, config.normalisation)

    step = max(1, int(np.ceil(filtered.shape[1] / max_points)))
    displayed = filtered[:, ::step]
    displayed_sfreq = signal.sampling_frequency / step
    if step > 1:
        warnings.append(
            f"The view is downsampled for display: 1 of every {step} samples is "
            f"shown at {displayed_sfreq:.1f} Hz. Segmentation uses every sample."
        )

    values = np.round(displayed.astype(np.float64), 4)
    return SignalWindowResponse(
        recording_id=recording_id,
        start_seconds=round(signal.start_seconds, 6),
        duration_seconds=round(signal.duration_seconds, 6),
        sampling_frequency=round(signal.sampling_frequency, 6),
        displayed_sampling_frequency=round(displayed_sfreq, 6),
        sample_count=int(displayed.shape[1]),
        unit=signal.unit,
        channels=[
            SignalChannelData(name=name, unit=signal.unit, data=row.tolist())
            for name, row in zip(signal.channel_names, values, strict=True)
        ],
        config=_config_response(config),
        warnings=warnings,
        quality=quality,
    )


def _window_bounds(
    sample_count: int, sampling_frequency: float, window_seconds: float, overlap: float
) -> list[tuple[int, int]]:
    window = int(round(window_seconds * sampling_frequency))
    if window < 8:
        raise ProcessingError("A window must hold at least 8 samples.")
    if window > sample_count:
        raise ProcessingError(
            f"A window of {window_seconds:g} s is longer than the recording "
            f"({sample_count / sampling_frequency:.1f} s)."
        )
    step = max(1, int(round(window * (1.0 - overlap))))
    return [(start, start + window) for start in range(0, sample_count - window + 1, step)]


def _band_powers(window: np.ndarray, sampling_frequency: float) -> tuple[dict[str, float], dict[str, float], list[str]]:
    """Welch power in fixed bands, averaged over the channels of the window."""
    sample_count = window.shape[1]
    nperseg = min(sample_count, max(16, int(round(sampling_frequency))))
    freqs, psd = welch(window, fs=sampling_frequency, nperseg=nperseg, axis=-1)
    nyquist = sampling_frequency / 2.0

    absolute: dict[str, float] = {}
    warnings: list[str] = []
    for name, (low, high) in BANDS.items():
        if low >= nyquist:
            warnings.append(
                f"Band {name} ({low:g}-{high:g} Hz) is above the Nyquist "
                f"frequency ({nyquist:g} Hz) and was skipped."
            )
            continue
        upper = min(high, nyquist)
        if upper < high:
            warnings.append(
                f"Band {name} was cut at the Nyquist frequency ({nyquist:g} Hz)."
            )
        mask = (freqs >= low) & (freqs <= upper)
        if not mask.any():
            continue
        power = np.trapezoid(psd[..., mask], freqs[mask], axis=-1)
        absolute[name] = float(np.mean(power))

    total = float(sum(absolute.values()))
    relative = {
        name: (value / total if total > 0 else 0.0) for name, value in absolute.items()
    }
    return absolute, relative, list(dict.fromkeys(warnings))


def segment_recording(
    path: Path,
    extension: str,
    sampling_frequency: float,
    recording_id: str,
    *,
    config: ProcessingConfig,
    window_seconds: float,
    overlap: float,
    channels: list[str] | None,
) -> SegmentResponse:
    """Filter the recording, cut it into windows and compute band powers."""
    warnings = validate_config(config, sampling_frequency)
    signal = load_signal(path, extension, sampling_frequency, channels)
    filtered = apply_filters(signal.data, signal.sampling_frequency, config)
    filtered = normalise(filtered, config.normalisation)

    bounds = _window_bounds(
        filtered.shape[1], signal.sampling_frequency, window_seconds, overlap
    )

    windows: list[WindowFeatures] = []
    feature_warnings: list[str] = []
    for index, (start, end) in enumerate(bounds[:MAX_RETURNED_WINDOWS]):
        chunk = filtered[:, start:end]
        absolute, relative, band_warnings = _band_powers(chunk, signal.sampling_frequency)
        for message in band_warnings:
            if message not in feature_warnings:
                feature_warnings.append(message)
        windows.append(
            WindowFeatures(
                index=index,
                start_seconds=round(signal.start_seconds + start / signal.sampling_frequency, 6),
                end_seconds=round(signal.start_seconds + end / signal.sampling_frequency, 6),
                rms=round(float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64)))), 6),
                band_power={k: round(v, 6) for k, v in absolute.items()},
                relative_power={k: round(v, 6) for k, v in relative.items()},
                total_power=round(sum(absolute.values()), 6),
            )
        )

    if len(bounds) > MAX_RETURNED_WINDOWS:
        warnings.append(
            f"The recording has {len(bounds)} windows. Only the first "
            f"{MAX_RETURNED_WINDOWS} are returned."
        )

    nyquist = signal.sampling_frequency / 2.0
    included = [name for name, (low, _) in BANDS.items() if low < nyquist]
    step_seconds = (bounds[1][0] - bounds[0][0]) / signal.sampling_frequency if len(bounds) > 1 else window_seconds

    return SegmentResponse(
        recording_id=recording_id,
        sampling_frequency=round(signal.sampling_frequency, 6),
        window_seconds=window_seconds,
        overlap=overlap,
        step_seconds=round(step_seconds, 6),
        window_count=len(bounds),
        returned_windows=len(windows),
        channels=signal.channel_names,
        bands={name: list(BANDS[name]) for name in included},
        config=_config_response(config),
        windows=windows,
        warnings=warnings + feature_warnings,
    )
