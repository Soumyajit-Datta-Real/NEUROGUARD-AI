"""Shared window features for CHB-MIT training and inference.

Every scored window gets band powers on two time scales:

- the analysis window (2 s by default);
- a longer context window (8 s by default) centred on the same midpoint and
  clipped at the recording edges.

Feature order is channel first, then band, then time scale: for each channel
the five band powers of the 2 s window followed by the five band powers of the
8 s window. Export and inference call these functions, so the feature vector
is identical in training and scoring.

Artifact rule (checked on the filtered analysis window):

- ``flat_channel``: any channel standard deviation below ``flat_std_uv``
  (0.05 uV by default);
- ``amplitude``: any channel peak-to-peak value above ``ptp_limit_uv``
  (2000 uV by default). The limit is high on purpose: filtered CHB-MIT seizure
  windows often exceed 500 uV on real recordings.

Per-recording normalisation (``per_recording_robust_z``): log1p band powers are
scaled per recording with the median and the interquartile range of that
recording's own kept windows (scale = IQR / 1.349, with a standard-deviation
fallback and a 1.0 fallback), then clipped to [-10, 10]. No labels are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import get_window

from app.ml.features import BAND_ORDER, band_power_matrix
from app.ml.features import EpochConfig as FilterConfig
from app.processing.config import BANDS

NORMALISATIONS = ("none", "per_recording_robust_z")
ARTIFACT_REASONS = ("flat_channel", "amplitude")
IQR_TO_STD = 1.349


@dataclass(frozen=True)
class SeizureFeatureConfig:
    window_seconds: float = 2.0
    context_seconds: float = 8.0
    normalisation: str = "per_recording_robust_z"
    flat_std_uv: float = 0.05
    ptp_limit_uv: float = 2000.0

    def __post_init__(self) -> None:
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        if self.context_seconds < self.window_seconds:
            raise ValueError("context_seconds must not be shorter than window_seconds.")
        if self.normalisation not in NORMALISATIONS:
            raise ValueError(
                f"normalisation must be one of {list(NORMALISATIONS)}, got "
                f"'{self.normalisation}'."
            )
        if self.flat_std_uv < 0:
            raise ValueError("flat_std_uv must not be negative.")
        if self.ptp_limit_uv <= 0:
            raise ValueError("ptp_limit_uv must be positive.")

    @property
    def scales(self) -> int:
        return 2 if self.context_seconds > self.window_seconds + 1e-9 else 1

    @property
    def features_per_channel(self) -> int:
        return len(BAND_ORDER) * self.scales

    def filter_config(
        self,
        *,
        low_cut: float = 0.5,
        high_cut: float = 45.0,
        notch_freq: float | None = 60.0,
    ) -> FilterConfig:
        return FilterConfig(
            epoch_seconds=self.window_seconds,
            offset_seconds=0.0,
            low_cut=low_cut,
            high_cut=high_cut,
            notch_freq=notch_freq,
        )


def window_artifact_reason(
    epoch_uv: np.ndarray, config: SeizureFeatureConfig
) -> str | None:
    """Return the artifact reason for one filtered window, or None when clean."""
    values = np.asarray(epoch_uv)
    if values.ndim != 2:
        raise ValueError("An epoch must have shape channels x samples.")
    if values.shape[1] == 0:
        raise ValueError("An epoch needs at least one sample.")
    if np.any(values.std(axis=1) < config.flat_std_uv):
        return "flat_channel"
    if np.any(np.ptp(values, axis=1) > config.ptp_limit_uv):
        return "amplitude"
    return None


class BandPowerCache:
    """Welch band powers for every half-segment start, averaged per window.

    Welch averaging is linear, so the band power of a window equals the mean
    of the per-segment band powers inside it. Segments use the same Hann
    window, constant detrend and density scaling as ``scipy.signal.welch`` in
    ``band_power_matrix``. One cache per filtered recording makes overlapping
    windows cheap to score.
    """

    def __init__(self, filtered_uv: np.ndarray, sampling_rate: float) -> None:
        values = np.asarray(filtered_uv)
        if values.ndim != 2:
            raise ValueError("Filtered signal must have shape channels x samples.")
        if sampling_rate <= 0:
            raise ValueError("The sampling rate must be positive.")
        self._values = values
        self.rate = float(sampling_rate)
        self.total = int(values.shape[1])
        self.channels = int(values.shape[0])
        self.nperseg = min(self.total, max(32, int(round(self.rate))))
        if self.nperseg < 8 or self.total < self.nperseg:
            raise ValueError("Signal is shorter than one Welch segment.")
        self.step = max(1, self.nperseg // 2)
        starts = np.arange(0, self.total - self.nperseg + 1, self.step)
        self.segment_starts = starts

        window = get_window("hann", self.nperseg)
        freqs = np.fft.rfftfreq(self.nperseg, d=1.0 / self.rate)
        window_power = float(np.sum(window**2) * self.rate)
        masks = []
        nyquist = self.rate / 2.0
        for name in BAND_ORDER:
            low, high = BANDS[name]
            if low >= nyquist:
                masks.append(None)
                continue
            mask = (freqs >= low) & (freqs <= min(high, nyquist))
            masks.append(mask if mask.any() else None)
        offsets = np.arange(self.nperseg)
        segment_powers = np.zeros(
            (len(starts), self.channels, len(BAND_ORDER)), dtype=np.float64
        )
        chunk = 256
        for begin in range(0, len(starts), chunk):
            block_starts = starts[begin : begin + chunk]
            index = block_starts[:, None] + offsets[None, :]
            segments = values[:, index].transpose(1, 0, 2).astype(np.float64)
            segments = segments - segments.mean(axis=-1, keepdims=True)
            spectrum = np.fft.rfft(segments * window, axis=-1)
            psd = (np.abs(spectrum) ** 2) / window_power
            if self.nperseg % 2 == 0:
                psd[..., 1:-1] *= 2.0
            else:
                psd[..., 1:] *= 2.0
            for band_index, mask in enumerate(masks):
                if mask is None:
                    continue
                segment_powers[
                    begin : begin + len(block_starts), :, band_index
                ] = np.trapezoid(psd[..., mask], freqs[mask], axis=-1)
        self._segment_powers = segment_powers

    def _uses_cache_grid(self, start: int, length: int) -> bool:
        nperseg = min(length, max(32, int(round(self.rate))))
        if nperseg != self.nperseg or length < nperseg:
            return False
        if start % self.step != 0:
            return False
        count = (length - nperseg) // self.step + 1
        first = start // self.step
        return first + count <= len(self._segment_powers)

    def window_powers(self, start: int, length: int) -> np.ndarray:
        """Band powers for one window: shape channels x bands."""
        start = int(start)
        length = int(length)
        if start < 0 or length <= 0 or start + length > self.total:
            raise ValueError("The analysis window is outside the recording.")
        if not self._uses_cache_grid(start, length):
            return band_power_matrix(
                self._values[:, start : start + length], self.rate
            )
        nperseg = self.nperseg
        count = (length - nperseg) // self.step + 1
        first = start // self.step
        return self._segment_powers[first : first + count].mean(axis=0)


def window_features(
    filtered_uv: np.ndarray,
    sampling_rate: float,
    start_sample: int,
    window_samples: int,
    config: SeizureFeatureConfig,
    *,
    cache: BandPowerCache | None = None,
) -> np.ndarray:
    """Band powers for one window: shape channels x (bands * scales)."""
    total = filtered_uv.shape[1]
    start = int(start_sample)
    stop = start + int(window_samples)
    if start < 0 or stop > total:
        raise ValueError("The analysis window is outside the recording.")
    if cache is not None:
        base = cache.window_powers(start, int(window_samples))
    else:
        base = band_power_matrix(filtered_uv[:, start:stop], sampling_rate)
    parts = [np.asarray(base, dtype=np.float32)]
    if config.scales == 2:
        pad = int(
            round((config.context_seconds - config.window_seconds) / 2.0 * sampling_rate)
        )
        context_start = max(0, start - pad)
        context_stop = min(total, stop + pad)
        if cache is not None:
            context = cache.window_powers(context_start, context_stop - context_start)
        else:
            context = band_power_matrix(
                filtered_uv[:, context_start:context_stop], sampling_rate
            )
        parts.append(np.asarray(context, dtype=np.float32))
    return np.concatenate(parts, axis=1).astype(np.float32)


def _robust_stats(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and robust scale for each feature column of log powers."""
    median = np.median(block, axis=0)
    q75, q25 = np.percentile(block, [75, 25], axis=0)
    scale = (q75 - q25) / IQR_TO_STD
    spread = block.std(axis=0)
    scale = np.where(scale < 1e-6, spread, scale)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return median, scale


def normalisation_stats(
    raw_powers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Flattened median and scale for robust per-recording normalisation."""
    values = np.maximum(np.asarray(raw_powers, dtype=np.float64), 0.0)
    if values.ndim < 2 or values.shape[0] == 0:
        raise ValueError("raw_powers must have at least one window and one feature.")
    matrix = np.log1p(values).reshape(values.shape[0], -1)
    return _robust_stats(matrix)


def prepare_feature_matrix(
    raw_powers: np.ndarray,
    groups: np.ndarray,
    normalisation: str = "none",
    *,
    log_power: bool = True,
    clip: float = 10.0,
    stats: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
    """Log-compress raw band powers, normalise per recording and flatten.

    ``raw_powers`` has shape windows x channels x features. ``groups`` holds
    the recording id for each window. Normalisation uses one recording's own
    windows only, so no other recording and no label affects its features.
    """
    if normalisation not in NORMALISATIONS:
        raise ValueError(
            f"normalisation must be one of {list(NORMALISATIONS)}, got "
            f"'{normalisation}'."
        )
    raw = np.asarray(raw_powers, dtype=np.float32)
    windows = int(raw.shape[0]) if raw.ndim else 0
    features = int(np.prod(raw.shape[1:])) if raw.ndim > 1 else 1
    result = np.empty((windows, features), dtype=np.float32)
    if windows == 0:
        return result
    if normalisation == "per_recording_robust_z":
        group_array = np.asarray(groups)
        if len(group_array) != windows:
            raise ValueError("groups must have one entry per window.")
        for group in np.unique(group_array):
            mask = group_array == group
            block = np.maximum(raw[mask].astype(np.float64), 0.0)
            if log_power:
                block = np.log1p(block)
            block = block.reshape(int(mask.sum()), -1)
            if stats is not None and group in stats:
                median = np.asarray(stats[group][0], dtype=np.float64)
                scale = np.asarray(stats[group][1], dtype=np.float64)
                if median.shape != (features,) or scale.shape != (features,):
                    raise ValueError(
                        "Stored normalisation stats do not match the feature shape."
                    )
                if np.any(scale <= 0) or not np.all(np.isfinite(scale)):
                    raise ValueError("Stored normalisation scale must be positive.")
            else:
                median, scale = _robust_stats(block)
            normalised = (block - median) / scale
            result[mask] = np.clip(normalised, -float(clip), float(clip)).astype(
                np.float32
            )
        return result
    # Log-compress in chunks so a large corpus does not need a full float64 copy.
    chunk = 65536
    for start in range(0, windows, chunk):
        stop = min(windows, start + chunk)
        block = np.maximum(raw[start:stop].astype(np.float64), 0.0)
        if log_power:
            block = np.log1p(block)
        result[start:stop] = block.reshape(stop - start, -1).astype(np.float32)
    return result
