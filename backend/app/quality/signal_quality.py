"""Simple signal-quality checks for scored windows.

The checks run on the raw model channels of each window, in microvolts:

- flat channel: standard deviation below ``FLAT_STD_UV`` (0.05 µV);
- high amplitude: peak-to-peak value above ``HIGH_PTP_UV`` (500 µV).

These are descriptive warnings, not artifact rejection. Every scored window is
still scored and kept. The summary counts flagged windows per channel so the
analysis view can show the real quality of the input.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

FLAT_STD_UV = 0.05
HIGH_PTP_UV = 500.0


def check_window(
    data_uv: np.ndarray, channel_names: Sequence[str]
) -> dict[str, Any]:
    """Check one window of shape channels x samples."""
    values = np.asarray(data_uv, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("Window data must be channels x samples.")
    if values.shape[0] != len(channel_names):
        raise ValueError("Channel names do not match the window data.")
    if values.shape[1] < 2:
        raise ValueError("A window needs at least 2 samples.")

    std = values.std(axis=1)
    peak_to_peak = np.ptp(values, axis=1)
    flat = [
        str(name)
        for name, value in zip(channel_names, std, strict=True)
        if value < FLAT_STD_UV
    ]
    high = [
        str(name)
        for name, value in zip(channel_names, peak_to_peak, strict=True)
        if value > HIGH_PTP_UV
    ]
    return {
        "flat_channels": flat,
        "high_amplitude_channels": high,
        "flagged": bool(flat or high),
    }


def summarise_windows(
    window_checks: Sequence[dict[str, Any]],
    channel_names: Sequence[str],
) -> dict[str, Any]:
    """Count quality flags over all scored windows and build warning strings."""
    names = [str(name) for name in channel_names]
    flat_counts = {name: 0 for name in names}
    high_counts = {name: 0 for name in names}
    flagged_windows = 0
    for check in window_checks:
        if check.get("flagged"):
            flagged_windows += 1
        for name in check.get("flat_channels", []):
            flat_counts[name] = flat_counts.get(name, 0) + 1
        for name in check.get("high_amplitude_channels", []):
            high_counts[name] = high_counts.get(name, 0) + 1

    total = len(window_checks)
    warnings: list[str] = []
    for name in names:
        if flat_counts[name]:
            warnings.append(
                f"Channel {name} is flat (std below {FLAT_STD_UV:g} µV) in "
                f"{flat_counts[name]} of {total} windows."
            )
    for name in names:
        if high_counts[name]:
            warnings.append(
                f"Channel {name} exceeds {HIGH_PTP_UV:g} µV peak-to-peak in "
                f"{high_counts[name]} of {total} windows."
            )
    return {
        "windows_checked": total,
        "flagged_windows": flagged_windows,
        "flat_window_count": sum(flat_counts.values()),
        "high_amplitude_window_count": sum(high_counts.values()),
        "flat_by_channel": {k: v for k, v in flat_counts.items() if v},
        "high_amplitude_by_channel": {k: v for k, v in high_counts.items() if v},
        "thresholds": {"flat_std_uv": FLAT_STD_UV, "high_ptp_uv": HIGH_PTP_UV},
        "warnings": warnings,
    }
