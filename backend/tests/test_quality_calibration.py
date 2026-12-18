"""Tests for signal quality checks, calibration and uncertainty."""

from __future__ import annotations

import numpy as np
import pytest

from app.ml.calibration import (
    binary_entropy,
    calibration_report,
    fit_temperature,
    temperature_probabilities,
)
from app.ml.features import band_power_matrix
from app.ml.seizure_features import (
    BandPowerCache,
    SeizureFeatureConfig,
    prepare_feature_matrix,
    window_artifact_reason,
    window_features,
)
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


def test_temperature_scaling_softens_overconfident_scores() -> None:
    # Two windows with logit 2.0 have different true labels, so the scores are
    # overconfident and the fitted temperature must be above 1.
    labels = ["seizure", "background", "background", "background"] * 5
    logits = [2.0, 2.0, -1.0, -2.0] * 5
    assert temperature_probabilities(0.0, 3.0) == pytest.approx(0.5)
    assert temperature_probabilities([2.0], 2.0)[0] == pytest.approx(
        1.0 / (1.0 + np.exp(-1.0))
    )
    sharp = temperature_probabilities(logits, 1.0)
    fitted = fit_temperature(labels, logits)
    assert fitted > 1.0
    soft = temperature_probabilities(logits, fitted)
    assert np.all(np.abs(soft - 0.5) < np.abs(sharp - 0.5))
    before = calibration_report(labels, sharp)
    after = calibration_report(labels, soft)
    assert after["brier_score"] < before["brier_score"]
    assert after["ece"] < before["ece"]


def test_fit_temperature_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        fit_temperature([], [])
    with pytest.raises(ValueError):
        fit_temperature(["other"], [0.0])
    with pytest.raises(ValueError):
        fit_temperature(["seizure"], [0.0, 1.0])
    with pytest.raises(ValueError):
        temperature_probabilities([0.0], 0.0)


def test_window_feature_config_validates() -> None:
    with pytest.raises(ValueError):
        SeizureFeatureConfig(window_seconds=0.0)
    with pytest.raises(ValueError):
        SeizureFeatureConfig(window_seconds=2.0, context_seconds=1.0)
    with pytest.raises(ValueError):
        SeizureFeatureConfig(normalisation="median")
    with pytest.raises(ValueError):
        SeizureFeatureConfig(ptp_limit_uv=0.0)
    assert SeizureFeatureConfig().features_per_channel == 10
    legacy = SeizureFeatureConfig(context_seconds=2.0, normalisation="none")
    assert legacy.features_per_channel == 5


def test_window_artifact_rule_flags_flat_and_high_amplitude() -> None:
    config = SeizureFeatureConfig()
    samples = int(2.0 * 256)
    clean = np.stack(
        [20.0 * np.sin(np.linspace(0, 6.28 * 8, samples)), 15.0 * np.cos(np.linspace(0, 6.28 * 4, samples))]
    ).astype(np.float32)
    assert window_artifact_reason(clean, config) is None
    flat = clean.copy()
    flat[1] = 0.0
    assert window_artifact_reason(flat, config) == "flat_channel"
    huge = clean.copy()
    huge[0, 10] = 2100.0
    assert window_artifact_reason(huge, config) == "amplitude"
    with pytest.raises(ValueError):
        window_artifact_reason(np.zeros(8), config)


def test_window_features_add_context_powers_and_match_edges() -> None:
    rate = 256.0
    signal = np.random.default_rng(3).normal(0, 5, size=(3, int(rate * 12))).astype(
        np.float32
    )
    config = SeizureFeatureConfig(window_seconds=2.0, context_seconds=8.0)
    row = window_features(signal, rate, int(5.0 * rate), int(2.0 * rate), config)
    assert row.shape == (3, 10)
    assert np.isfinite(row).all() and (row >= 0).all()
    # At the start the context window is clipped, but it still has two scales.
    edge = window_features(signal, rate, 0, int(2.0 * rate), config)
    assert edge.shape == (3, 10)
    legacy = SeizureFeatureConfig(window_seconds=2.0, context_seconds=2.0)
    assert window_features(signal, rate, 0, int(2.0 * rate), legacy).shape == (3, 5)
    with pytest.raises(ValueError):
        window_features(signal, rate, signal.shape[1] - 10, int(2.0 * rate), config)


def test_band_power_cache_matches_direct_welch() -> None:
    rng = np.random.default_rng(0)
    rate = 256.0
    signal = rng.normal(0, 20, size=(4, int(rate * 20))).astype(np.float32)
    cache = BandPowerCache(signal, rate)
    for start, length in ((0, 512), (3 * 256, 512), (5 * 256, 2048), (17 * 256, 512)):
        cached = cache.window_powers(start, length)
        direct = band_power_matrix(signal[:, start : start + length], rate).astype(
            np.float64
        )
        assert np.allclose(cached, direct, rtol=1e-5, atol=1e-4)
    config = SeizureFeatureConfig()
    cached_row = window_features(signal, rate, 3 * 256, 512, config, cache=cache)
    direct_row = window_features(signal, rate, 3 * 256, 512, config)
    assert np.allclose(cached_row, direct_row, rtol=1e-5, atol=1e-4)
    with pytest.raises(ValueError):
        BandPowerCache(signal[:, :5], rate)
    with pytest.raises(ValueError):
        cache.window_powers(0, signal.shape[1] + 1)


def test_prepare_feature_matrix_normalises_each_recording_alone() -> None:
    rng = np.random.default_rng(4)
    base = rng.uniform(0.5, 5.0, size=(40, 2, 3)).astype(np.float32)
    other = base.copy()
    groups = np.asarray(["r1"] * 20 + ["r2"] * 20)
    raw = np.concatenate([base[:20], other[20:] * 7.0 + 12.0])
    plain = prepare_feature_matrix(raw, groups, "none")
    normalised = prepare_feature_matrix(raw, groups, "per_recording_robust_z")
    assert normalised.shape == (40, 6)
    assert normalised.dtype == np.float32
    # Each recording block has zero median and unit IQR-based scale per column.
    for name in ("r1", "r2"):
        block = normalised[groups == name]
        assert np.allclose(np.median(block, axis=0), 0.0, atol=1e-5)
        q75, q25 = np.percentile(block, [75, 25], axis=0)
        assert np.allclose((q75 - q25) / 1.349, 1.0, atol=1e-4)
    assert not np.allclose(plain[:20], normalised[:20])
    # The robust transform of a shifted block matches the original block.
    shifted = prepare_feature_matrix(raw, groups, "per_recording_robust_z")
    assert np.allclose(normalised, shifted)
    # Only the per-recording scale changed: matching standardised rows differ
    # between recordings that had different raw levels.
    assert not np.allclose(
        normalised[groups == "r1"], normalised[groups == "r2"]
    )
    with pytest.raises(ValueError):
        prepare_feature_matrix(raw, groups, "median")
    with pytest.raises(ValueError):
        prepare_feature_matrix(raw, groups[:10], "per_recording_robust_z")
