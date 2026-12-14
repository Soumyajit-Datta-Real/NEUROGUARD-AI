"""Epoch extraction and Welch band-power features.

Features are computed per channel, per epoch. A rejected epoch is counted with
its reason so the export never hides lost data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import welch

from app.processing.config import BANDS, ProcessingConfig
from app.processing.engine import apply_filters

BAND_ORDER: tuple[str, ...] = tuple(BANDS)


@dataclass(frozen=True)
class EpochConfig:
    epoch_seconds: float = 3.0
    offset_seconds: float = 0.5
    low_cut: float = 1.0
    high_cut: float = 40.0
    notch_freq: float | None = None
    ptp_limit_uv: float = 150.0
    flat_std_uv: float = 0.05
    overlap: float = 0.0


@dataclass
class EpochBatch:
    features: np.ndarray  # epochs x channels x bands
    onsets: np.ndarray  # onset of each kept epoch
    indices: np.ndarray  # position of each kept epoch in the input list
    rejected: int
    reasons: dict[str, int]
    epochs: np.ndarray | None = None  # kept raw epochs, only when asked for


def filter_signal(data_uv: np.ndarray, sampling_frequency: float, config: EpochConfig) -> np.ndarray:
    """Band-pass and notch filter the whole recording before epoching."""
    processing = ProcessingConfig(
        low_cut=config.low_cut,
        high_cut=config.high_cut,
        notch_freq=config.notch_freq,
        normalisation="none",
    )
    return apply_filters(data_uv, sampling_frequency, processing)


def band_power_matrix(data_uv: np.ndarray, sampling_frequency: float) -> np.ndarray:
    """Welch power for each channel and each fixed band. Shape: channels x bands."""
    sample_count = data_uv.shape[1]
    nperseg = min(sample_count, max(32, int(round(sampling_frequency))))
    freqs, psd = welch(data_uv, fs=sampling_frequency, nperseg=nperseg, axis=-1)

    powers = np.zeros((data_uv.shape[0], len(BAND_ORDER)), dtype=np.float32)
    nyquist = sampling_frequency / 2.0
    for index, name in enumerate(BAND_ORDER):
        low, high = BANDS[name]
        if low >= nyquist:
            continue
        mask = (freqs >= low) & (freqs <= min(high, nyquist))
        if mask.any():
            powers[:, index] = np.trapezoid(psd[:, mask], freqs[mask], axis=-1)
    return powers


def extract_features(
    data_uv: np.ndarray,
    sampling_frequency: float,
    onsets: list[float] | np.ndarray,
    config: EpochConfig,
    *,
    keep_epochs: bool = False,
) -> EpochBatch:
    """Cut epochs from already filtered data and compute one feature row each.

    With ``keep_epochs`` the kept raw epochs are returned too, for a model that
    runs on the time series instead of the band powers.
    """
    epoch_samples = int(round(config.epoch_seconds * sampling_frequency))
    if epoch_samples < 8:
        raise ValueError("An epoch must hold at least 8 samples.")
    sample_count = data_uv.shape[1]

    features: list[np.ndarray] = []
    kept_epochs: list[np.ndarray] = []
    kept_onsets: list[float] = []
    kept_indices: list[int] = []
    reasons = {"outside_recording": 0, "amplitude": 0, "flat_channel": 0}

    for index, onset in enumerate(onsets):
        start = int(round((float(onset) + config.offset_seconds) * sampling_frequency))
        end = start + epoch_samples
        if start < 0 or end > sample_count:
            reasons["outside_recording"] += 1
            continue
        epoch = data_uv[:, start:end]
        if np.any(epoch.std(axis=1) < config.flat_std_uv):
            reasons["flat_channel"] += 1
            continue
        if np.any(np.ptp(epoch, axis=1) > config.ptp_limit_uv):
            reasons["amplitude"] += 1
            continue
        features.append(band_power_matrix(epoch, sampling_frequency))
        if keep_epochs:
            kept_epochs.append(epoch.copy())
        kept_onsets.append(float(onset))
        kept_indices.append(index)

    rejected = int(sum(reasons.values()))
    stacked = (
        np.stack(features)
        if features
        else np.zeros((0, data_uv.shape[0], len(BAND_ORDER)), dtype=np.float32)
    )
    return EpochBatch(
        features=stacked,
        onsets=np.asarray(kept_onsets, dtype=np.float64),
        indices=np.asarray(kept_indices, dtype=np.int64),
        rejected=rejected,
        reasons=reasons,
        epochs=np.stack(kept_epochs) if kept_epochs else None,
    )


def window_onsets(duration_seconds: float, epoch_seconds: float, overlap: float) -> list[float]:
    """Evenly spaced window starts for a labelled segment."""
    if not 0.0 <= overlap < 1.0:
        raise ValueError("Overlap must be between 0 and 1 (exclusive).")
    step = epoch_seconds * (1.0 - overlap)
    starts = np.arange(0.0, max(0.0, duration_seconds - epoch_seconds) + 1e-9, step)
    return [round(float(value), 6) for value in starts]
