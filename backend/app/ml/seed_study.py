"""Repeat one training run with several seeds and summarise the test scores.

Each seed writes its own model folder under ``--output`` and one shared
``summary.json`` holds the per-seed scores and their mean, standard deviation,
minimum and maximum. Only test metrics from held-out subjects are summarised.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from app.ml import baseline, eegnet


def parse_seeds(text: str) -> tuple[int, ...]:
    seeds = tuple(int(part) for part in text.replace(" ", "").split(",") if part)
    if not seeds:
        raise ValueError("Give at least one seed, for example 42,43,44.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be different.")
    return seeds


def summarise(values: Sequence[float]) -> dict:
    """Mean, sample standard deviation (ddof=1), min, max and the raw values."""
    array = np.asarray(values, dtype=np.float64)
    spread = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": spread,
        "min": float(array.min()),
        "max": float(array.max()),
        "values": [float(value) for value in array],
    }


def run_seed_study(
    features_dir: Path,
    output_dir: Path,
    *,
    model: str,
    seeds: Sequence[int] = (42, 43, 44),
    epochs: int | None = None,
    progress: Callable[[str], None] | None = print,
) -> dict:
    if model not in ("baseline", "eegnet"):
        raise ValueError("Model must be 'baseline' or 'eegnet'.")
    if not seeds:
        raise ValueError("Give at least one seed.")

    folder = Path(features_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    runs: list[dict] = []
    dataset = ""
    for seed in seeds:
        run_dir = output / f"seed-{seed}"
        if model == "baseline":
            config = baseline.BaselineConfig(
                seed=seed, **({"epochs": epochs} if epochs is not None else {})
            )
            run = baseline.run_from_features(folder, run_dir, config=config, progress=None)
        else:
            config = eegnet.EEGNetConfig(
                seed=seed, **({"epochs": epochs} if epochs is not None else {})
            )
            run = eegnet.run_from_raw(folder, run_dir, config=config, progress=None)
        dataset = str(run.get("dataset", ""))
        entry = {
            "seed": seed,
            "test_accuracy": run["test"]["accuracy"],
            "test_balanced_accuracy": run["test"]["balanced_accuracy"],
            "test_macro_f1": run["test"]["macro_f1"],
            "test_auc_macro_ovr": run["test"]["auc_macro_ovr"],
            "best_epoch": run["best_epoch"],
            "epochs_run": run["epochs_run"],
        }
        runs.append(entry)
        if progress:
            progress(
                f"{model} {dataset} seed {seed}: accuracy "
                f"{entry['test_accuracy']:.3f}, balanced accuracy "
                f"{entry['test_balanced_accuracy']:.3f}, best epoch {entry['best_epoch']}"
            )

    default_epochs = (
        baseline.DEFAULT_EPOCHS if model == "baseline" else eegnet.DEFAULT_EPOCHS
    )
    summary = {
        "model": model,
        "dataset": dataset,
        "seeds": list(seeds),
        "epochs_budget": int(epochs if epochs is not None else default_epochs),
        "test_accuracy": summarise([entry["test_accuracy"] for entry in runs]),
        "test_balanced_accuracy": summarise(
            [entry["test_balanced_accuracy"] for entry in runs]
        ),
        "test_macro_f1": summarise([entry["test_macro_f1"] for entry in runs]),
        "test_auc_macro_ovr": summarise(
            [entry["test_auc_macro_ovr"] for entry in runs]
        ),
        "runs": runs,
        "note": (
            "Standard deviation is the sample standard deviation over seeds "
            "(ddof=1). Test metrics come from held-out subjects only."
        ),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train one model with several seeds.")
    parser.add_argument("--model", choices=("baseline", "eegnet"), required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)

    try:
        summary = run_seed_study(
            Path(args.features),
            Path(args.output),
            model=args.model,
            seeds=parse_seeds(args.seeds),
            epochs=args.epochs,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for key, label in (
        ("test_accuracy", "accuracy"),
        ("test_balanced_accuracy", "balanced accuracy"),
    ):
        stats = summary[key]
        print(
            f"{summary['model']} {summary['dataset']} {label}: "
            f"mean {stats['mean']:.3f}, std {stats['std']:.3f}, "
            f"range {stats['min']:.3f}-{stats['max']:.3f}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
