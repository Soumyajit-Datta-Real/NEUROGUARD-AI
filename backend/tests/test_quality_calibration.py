"""Tests for signal quality checks, calibration and uncertainty."""

from __future__ import annotations

import numpy as np
import pytest

from app.ml.calibration import binary_entropy, calibration_report
from app.quality import signal_quality


def test_check_window_flags_flat_and_high_amplitude() -> None:
    samples = 64
    flat = np.zeros(samples, dtype=np.float32)
    normal = 10.0 * np.sin(np.linspace(0, 6.28, samples)).astype(np.float32)
    huge = np.zeros(samples, dtype=np.float32)
    huge[0] = 400.0
    huge[1] = -400.0
    data = np.stack([flat, normal, huge])

    check = signal_quality.check_window(data, ["flat", "ok", "huge"])
    assert check["flat_channels"] == ["flat"]
    assert check["high_amplitude_channels"] == ["huge"]
    assert check["flagged"] is True

    summary = signal_quality.summarise_windows(
        [check, {"flat_channels": [], "high_amplitude_channels": [], "flagged": False}],
        ["flat", "ok", "huge"],
    )
    assert summary["windows_checked"] == 2
    assert summary["flagged_windows"] == 1
    assert summary["flat_by_channel"] == {"flat": 1}
    assert summary["high_amplitude_by_channel"] == {"huge": 1}
    assert any("flat" in warning for warning in summary["warnings"])
    assert any("huge" in warning for warning in summary["warnings"])


def test_quality_summary_without_problems_has_no_warnings() -> None:
    summary = signal_quality.summarise_windows(
        [{"flat_channels": [], "high_amplitude_channels": [], "flagged": False}],
        ["Fp1-F7"],
    )
    assert summary["flagged_windows"] == 0
    assert summary["warnings"] == []


def test_check_window_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        signal_quality.check_window(np.zeros(8), ["a"])
    with pytest.raises(ValueError):
        signal_quality.check_window(np.zeros((2, 8)), ["a"])


def test_binary_entropy_bounds() -> None:
    assert binary_entropy(0.0) == 0.0
    assert binary_entropy(1.0) == 0.0
    assert binary_entropy(0.5) == pytest.approx(1.0)
    assert binary_entropy(0.1) == pytest.approx(0.469, abs=1e-3)
    assert binary_entropy(0.9) == pytest.approx(binary_entropy(0.1))
    with pytest.raises(ValueError):
        binary_entropy(1.2)


def test_calibration_report_matches_hand_values() -> None:
    report = calibration_report(
        ["background", "seizure"], [0.1, 0.9], bins=10
    )
    assert report["samples"] == 2
    assert report["positives"] == 1
    assert report["brier_score"] == pytest.approx(0.01)
    assert report["ece"] == pytest.approx(0.1)
    filled = [item for item in report["reliability"] if item["count"]]
    assert len(filled) == 2
    assert filled[0]["observed_rate"] == 0.0
    assert filled[1]["observed_rate"] == 1.0


def test_calibration_report_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        calibration_report([], [])
    with pytest.raises(ValueError):
        calibration_report(["other"], [0.5])
    with pytest.raises(ValueError):
        calibration_report(["seizure"], [1.5])
    with pytest.raises(ValueError):
        calibration_report(["seizure"], [0.5, 0.6])
