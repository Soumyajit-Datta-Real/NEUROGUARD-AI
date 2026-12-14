"""Logistic-regression baseline in PyTorch.

The baseline runs on the exported band-power features. It is small on purpose:
it shows that the split, the feature files and the metrics work end to end
before a deep model is trained.

Rules:
- The scaler uses training-partition statistics only.
- Validation picks the best epoch. Test is scored once, with that checkpoint.
- Test metrics come only from held-out subjects.
- scikit-learn is not used; it cannot load on this machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn

from app.ml.metrics import balanced_accuracy, summary
from app.ml.split import subject_split

DEFAULT_EPOCHS = 300


@dataclass(frozen=True)
class BaselineConfig:
    epochs: int = DEFAULT_EPOCHS
    learning_rate: float = 0.01
    weight_decay: float = 1e-3
    batch_size: int = 64
    patience: int = 60
    seed: int = 42
    log_power: bool = True


def load_corpus(features_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    folder = Path(features_dir)
    archive_path = folder / "features.npz"
    if not archive_path.is_file():
        raise ValueError(f"{archive_path} is missing. Run the feature export first.")
    archive = np.load(archive_path, allow_pickle=False)
    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    return (
        np.asarray(archive["X"], dtype=np.float32),
        np.asarray(archive["y"]).astype(str),
        np.asarray(archive["subjects"]).astype(str),
        meta,
    )


def prepare_matrix(features: np.ndarray, *, log_power: bool = True) -> np.ndarray:
    """Flatten channel x band features and compress the power scale."""
    values = np.maximum(np.asarray(features, dtype=np.float64), 0.0)
    if log_power:
        values = np.log1p(values)
    return values.reshape(values.shape[0], -1)


def fit_scaler(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_scaler(matrix: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((matrix - mean) / std).astype(np.float32)


def build_model(input_dim: int, n_classes: int) -> nn.Linear:
    return nn.Linear(input_dim, n_classes)


def predict_proba(
    model: nn.Module, matrix: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    scaled = apply_scaler(matrix, mean, std)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(scaled))
        return torch.softmax(logits, dim=1).numpy()


def _label_indices(targets: Sequence[str], labels: Sequence[str]) -> np.ndarray:
    index = {label: position for position, label in enumerate(labels)}
    missing = [target for target in targets if target not in index]
    if missing:
        raise ValueError(f"Targets are not in the label list: {sorted(set(missing))}.")
    return np.asarray([index[target] for target in targets], dtype=np.int64)


def _class_weights(train_indices: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(train_indices, minlength=n_classes).astype(np.float64)
    weights = np.zeros(n_classes, dtype=np.float64)
    present = counts > 0
    weights[present] = counts.sum() / (present.sum() * counts[present])
    return weights


def train_baseline(
    features: np.ndarray,
    targets: Sequence[str],
    subjects: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
    split: dict | None = None,
    config: BaselineConfig = BaselineConfig(),
    output_dir: Path | None = None,
    dataset_name: str = "",
    progress: Callable[[str], None] | None = print,
) -> dict:
    targets_array = np.asarray(targets).astype(str)
    subjects_array = np.asarray(subjects).astype(str)
    names = list(labels) if labels is not None else sorted(set(targets_array.tolist()))
    if len(names) < 2:
        raise ValueError("The baseline needs at least two classes.")

    split = split or subject_split(sorted(set(subjects_array.tolist())))
    masks = {
        "train": np.isin(subjects_array, split["train"]),
        "validation": np.isin(subjects_array, split["validation"]),
        "test": np.isin(subjects_array, split["test"]),
    }
    for partition, mask in masks.items():
        if not mask.any():
            raise ValueError(
                f"The {partition} partition has no epochs. Add more subjects first."
            )

    matrix = prepare_matrix(features, log_power=config.log_power)
    mean, std = fit_scaler(matrix[masks["train"]])
    scaled = apply_scaler(matrix, mean, std)

    y = _label_indices(targets_array.tolist(), names)
    weights = _class_weights(y[masks["train"]], len(names))

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    model = build_model(scaled.shape[1], len(names))
    optimiser = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loss_function = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

    x_train = torch.from_numpy(scaled[masks["train"]])
    y_train = torch.from_numpy(y[masks["train"]])
    x_validation = torch.from_numpy(scaled[masks["validation"]])
    y_validation = y[masks["validation"]]

    best_state: dict | None = None
    best_score = -1.0
    best_epoch = 0
    since_best = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        order = torch.randperm(len(x_train))
        for start in range(0, len(order), config.batch_size):
            batch = order[start : start + config.batch_size]
            optimiser.zero_grad()
            loss = loss_function(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimiser.step()

        model.eval()
        with torch.no_grad():
            predicted = model(x_validation).argmax(dim=1).numpy()
        score = balanced_accuracy(
            [names[index] for index in y_validation], [names[index] for index in predicted], names
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            since_best = 0
            best_state = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
        else:
            since_best += 1
            if since_best >= config.patience:
                break

    if best_state is None:
        raise ValueError("Training did not produce a checkpoint.")
    model.load_state_dict(best_state)

    def evaluate(mask: np.ndarray, partition: str) -> dict:
        probabilities = predict_proba(model, matrix[mask], mean, std)
        predicted = np.asarray(names)[probabilities.argmax(axis=1)]
        report = summary(targets_array[mask], predicted, scores=probabilities, labels=names)
        report["partition"] = partition
        if progress:
            progress(
                f"{partition}: {report['samples']} epochs, accuracy "
                f"{report['accuracy']:.3f}, balanced accuracy "
                f"{report['balanced_accuracy']:.3f}"
            )
        return report

    if progress:
        progress(f"best epoch {best_epoch} with validation balanced accuracy {best_score:.3f}")

    run = {
        "dataset": dataset_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "logistic regression",
        "labels": names,
        "config": asdict(config),
        "feature_shape": list(np.asarray(features).shape[1:]),
        "train_samples": int(masks["train"].sum()),
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "split": split,
        "class_weights": {name: round(float(value), 6) for name, value in zip(names, weights, strict=True)},
        "validation": evaluate(masks["validation"], "validation"),
        "test": evaluate(masks["test"], "test"),
        "note": (
            "Test metrics come from held-out subjects only. This is a baseline, "
            "not a clinical result."
        ),
    }

    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "feature_mean": mean,
                "feature_std": std,
                "labels": names,
                "input_shape": list(np.asarray(features).shape[1:]),
                "config": asdict(config),
            },
            output / "model.pt",
        )
        (output / "metrics.json").write_text(json.dumps(run, indent=2) + "\n")
        (output / "split.json").write_text(json.dumps(split, indent=2) + "\n")

    return run


def load_checkpoint(path: Path) -> tuple[nn.Linear, dict]:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = build_model(int(np.prod(checkpoint["input_shape"])), len(checkpoint["labels"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def run_from_features(
    features_dir: Path,
    output_dir: Path,
    *,
    config: BaselineConfig = BaselineConfig(),
    progress: Callable[[str], None] | None = print,
) -> dict:
    features, targets, subjects, meta = load_corpus(features_dir)
    split_path = Path(features_dir) / "split.json"
    split = json.loads(split_path.read_text()) if split_path.is_file() else None
    return train_baseline(
        features,
        targets,
        subjects,
        split=split,
        config=config,
        output_dir=output_dir,
        dataset_name=str(meta.get("dataset", "")),
        progress=progress,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the logistic-regression baseline.")
    parser.add_argument("--features", default="data/features/eegmat")
    parser.add_argument("--output", default="models/baseline-eegmat")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    args = parser.parse_args(argv)

    config = BaselineConfig(
        epochs=args.epochs, seed=args.seed, learning_rate=args.learning_rate
    )
    try:
        run = run_from_features(Path(args.features), Path(args.output), config=config)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"{run['dataset']}: test accuracy {run['test']['accuracy']:.3f}, "
        f"balanced accuracy {run['test']['balanced_accuracy']:.3f}, "
        f"saved to {args.output}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
