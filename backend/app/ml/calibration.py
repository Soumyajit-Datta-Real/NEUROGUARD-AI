"""Probability calibration report, temperature scaling and a checkpoint CLI.

The report compares predicted seizure probabilities with the observed seizure
fraction on a labelled partition:

- Brier score: mean squared error of the probability, lower is better.
- Expected calibration error (ECE): weighted mean gap between mean predicted
  probability and observed rate across equal-width bins, lower is better.
- Reliability bins: the values behind the ECE.

Temperature scaling fits one positive factor T on validation logits by
minimising the negative log-likelihood: probability = sigmoid(logit / T).
T > 1 makes scores less extreme; T < 1 makes them sharper. Test labels are
never used for fitting.

The entropy helper is the uncertainty value used on candidate events: the
binary entropy of the smoothed seizure probability, scaled to 0-1. Zero means a
firm score; one means a score near 0.5.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import minimize_scalar

TEMPERATURE_BOUNDS = (0.01, 100.0)


def binary_entropy(probability: float) -> float:
    """Scaled binary entropy of one probability, in [0, 1]."""
    value = float(probability)
    if not 0.0 <= value <= 1.0:
        raise ValueError("Probability must be between 0 and 1.")
    if value <= 0.0 or value >= 1.0:
        return 0.0
    entropy = -value * np.log2(value) - (1.0 - value) * np.log2(1.0 - value)
    return float(max(0.0, min(1.0, entropy)))


def _binary_targets(y_true: Sequence[object]) -> np.ndarray:
    truth = np.asarray([str(value) for value in y_true])
    positive = np.isin(truth, ["seizure", "1"])
    negative = np.isin(truth, ["background", "0"])
    if not (positive | negative).all():
        raise ValueError("Labels must be background/seizure or 0/1.")
    return positive.astype(np.float64)


def temperature_probabilities(
    logits: Sequence[float], temperature: float = 1.0
) -> np.ndarray:
    """Seizure probability from logits with one temperature factor."""
    value = float(temperature)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("temperature must be a positive number.")
    scaled = np.clip(np.asarray(logits, dtype=np.float64) / value, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-scaled))


def fit_temperature(
    y_true: Sequence[object],
    logits: Sequence[float],
    *,
    bounds: tuple[float, float] = TEMPERATURE_BOUNDS,
) -> float:
    """Fit one temperature factor by negative log-likelihood on validation data."""
    targets = _binary_targets(y_true)
    values = np.asarray(logits, dtype=np.float64)
    if targets.shape != values.shape:
        raise ValueError("y_true and logits must have the same length.")
    if targets.size == 0:
        raise ValueError("No samples were given.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Logits must be finite numbers.")
    if len(bounds) != 2 or not 0 < bounds[0] <= bounds[1]:
        raise ValueError("bounds must be two positive numbers in order.")

    def negative_log_likelihood(log_temperature: float) -> float:
        probabilities = np.clip(
            temperature_probabilities(values, float(np.exp(log_temperature))),
            1e-12,
            1.0 - 1e-12,
        )
        return float(
            -np.mean(
                targets * np.log(probabilities)
                + (1.0 - targets) * np.log(1.0 - probabilities)
            )
        )

    result = minimize_scalar(
        negative_log_likelihood,
        bounds=(float(np.log(bounds[0])), float(np.log(bounds[1]))),
        method="bounded",
    )
    if not result.success:
        raise ValueError(f"Temperature fitting failed: {result.message}")
    return float(min(max(np.exp(float(result.x)), bounds[0]), bounds[1]))


def calibration_report(
    y_true: Sequence[object], probabilities: Sequence[float], *, bins: int = 10
) -> dict:
    """Brier score, ECE and reliability bins for binary labels."""
    truth = np.asarray([str(value) for value in y_true])
    probs = np.asarray(probabilities, dtype=np.float64)
    if truth.shape != probs.shape:
        raise ValueError("y_true and probabilities must have the same length.")
    if truth.size == 0:
        raise ValueError("No samples were given.")
    if bins < 1:
        raise ValueError("bins must be at least 1.")
    if not np.all((probs >= 0.0) & (probs <= 1.0)):
        raise ValueError("Probabilities must be between 0 and 1.")
    positive = np.isin(truth, ["seizure", "1"])
    negative = np.isin(truth, ["background", "0"])
    if not (positive | negative).all():
        raise ValueError("Labels must be background/seizure or 0/1.")
    observed = positive.astype(np.float64)

    brier = float(np.mean((probs - observed) ** 2))
    edges = np.linspace(0.0, 1.0, bins + 1)
    reliability: list[dict] = []
    ece = 0.0
    for index in range(bins):
        low, high = float(edges[index]), float(edges[index + 1])
        if index == bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        count = int(mask.sum())
        if count == 0:
            reliability.append(
                {
                    "bin_lower": round(low, 4),
                    "bin_upper": round(high, 4),
                    "count": 0,
                    "mean_probability": None,
                    "observed_rate": None,
                }
            )
            continue
        mean_probability = float(probs[mask].mean())
        observed_rate = float(observed[mask].mean())
        ece += (count / len(probs)) * abs(mean_probability - observed_rate)
        reliability.append(
            {
                "bin_lower": round(low, 4),
                "bin_upper": round(high, 4),
                "count": count,
                "mean_probability": round(mean_probability, 6),
                "observed_rate": round(observed_rate, 6),
            }
        )
    return {
        "samples": int(len(probs)),
        "positives": int(positive.sum()),
        "brier_score": round(brier, 6),
        "ece": round(float(ece), 6),
        "bins": bins,
        "reliability": reliability,
    }


def run_calibration(
    features_dir: Path,
    model_dir: Path,
    *,
    bins: int = 10,
) -> dict:
    """Score validation and test patients and save the calibration report."""
    from app.ml import seizure

    folder = Path(model_dir)
    checkpoint_path = folder / "model.pt"
    if not checkpoint_path.is_file():
        raise ValueError(f"{checkpoint_path} is missing.")
    corpus = seizure.load_corpus(Path(features_dir))
    model, checkpoint = seizure.load_checkpoint(checkpoint_path)
    split = checkpoint.get("split")
    if not isinstance(split, dict) or "cases" not in split:
        raise ValueError("The checkpoint has no patient split.")

    import torch  # local import: only needed for saving the checkpoint

    temperature = float(checkpoint.get("temperature", 1.0))
    matrix = seizure.prepare_corpus_matrix(corpus, checkpoint.get("feature_config"))
    probability = seizure.predict_seizure_probability(
        model,
        matrix,
        checkpoint["feature_mean"],
        checkpoint["feature_std"],
        temperature,
    )
    raw_probability = seizure.predict_seizure_probability(
        model,
        matrix,
        checkpoint["feature_mean"],
        checkpoint["feature_std"],
        1.0,
    )

    report: dict = {
        "method": (
            "Bin probabilities into equal-width bins; compare mean predicted "
            "probability with observed seizure fraction. Temperature scaling "
            "saved in the checkpoint is applied before the bins."
        ),
        "temperature": temperature,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "bins": {},
        "uncalibrated_bins": {},
    }
    for partition in ("validation", "test"):
        cases = split["cases"].get(partition) or []
        mask = np.isin(corpus.subjects, cases)
        if not mask.any():
            continue
        report["bins"][partition] = calibration_report(
            corpus.y[mask], probability[mask], bins=bins
        )
        report["uncalibrated_bins"][partition] = calibration_report(
            corpus.y[mask], raw_probability[mask], bins=bins
        )

    checkpoint["calibration"] = report
    torch.save(checkpoint, checkpoint_path)
    metrics_path = folder / "metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["calibration"] = report
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute a calibration report for a seizure checkpoint."
    )
    parser.add_argument("--features", default="data/features/chbmit")
    parser.add_argument("--model", required=True)
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args(argv)
    try:
        report = run_calibration(
            Path(args.features), Path(args.model), bins=args.bins
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for partition, result in report["bins"].items():
        print(
            f"{partition}: Brier {result['brier_score']:.4f}, ECE {result['ece']:.4f}, "
            f"{result['samples']} windows, {result['positives']} seizure"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
