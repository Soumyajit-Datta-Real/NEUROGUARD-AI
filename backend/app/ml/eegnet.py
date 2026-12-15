"""EEGNet on raw epochs, trained and scored the same way as the baseline.

The baseline runs on band powers. EEGNet (Lawhern et al., 2018) runs on the
filtered time series, so it can learn time and space patterns that the band
powers throw away.

Rules:
- The split is the same subject-wise split as the baseline.
- Validation picks the best epoch. Test is scored once, with that checkpoint.
- Each epoch is resampled to ``target_rate`` and standardised per channel.
  The standardisation uses that epoch alone, so it cannot leak between
  partitions.
- scikit-learn is not used; it cannot load on this machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from scipy.signal import resample_poly
from torch import nn

from app.ml.baseline import _class_weights, _label_indices
from app.ml.metrics import balanced_accuracy, summary
from app.ml.split import subject_split

DEFAULT_EPOCHS = 50


@dataclass(frozen=True)
class EEGNetConfig:
    epochs: int = DEFAULT_EPOCHS
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 12
    seed: int = 42
    target_rate: float = 128.0
    f1: int = 8
    depth: int = 2
    kernel_length: int = 64
    dropout: float = 0.25
    num_threads: int = 4


class EEGNet(nn.Module):
    """Compact EEGNet: temporal convolution, depthwise spatial filter, separable convolution."""

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        *,
        f1: int = 8,
        depth: int = 2,
        kernel_length: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        f2 = f1 * depth
        self.features = nn.Sequential(
            nn.Conv2d(1, f1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f2, (n_channels, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
            nn.Conv2d(f2, f2, (1, 16), padding=(0, 8), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            size = self.features(torch.zeros(1, 1, n_channels, n_samples)).numel()
        self.classifier = nn.Linear(size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)  # batch, 1, channels, samples
        x = self.features(x)
        return self.classifier(x.flatten(1))


def resample_epochs(
    raw: np.ndarray,
    source_rate: float,
    target_rate: float = 128.0,
    *,
    chunk: int = 256,
) -> np.ndarray:
    """Resample raw epochs to ``target_rate`` with an anti-aliasing filter."""
    if source_rate <= 0:
        raise ValueError("The sampling rate must be positive.")
    if np.isclose(source_rate, target_rate):
        return np.asarray(raw, dtype=np.float32)
    ratio = Fraction(target_rate / source_rate).limit_denominator(1000)
    blocks = []
    for start in range(0, len(raw), chunk):
        block = np.asarray(raw[start : start + chunk], dtype=np.float32)
        blocks.append(
            resample_poly(
                block, ratio.numerator, ratio.denominator, axis=-1
            ).astype(np.float32)
        )
    return np.ascontiguousarray(np.concatenate(blocks), dtype=np.float32)


def normalise_epochs(raw: np.ndarray) -> np.ndarray:
    """Standardise each epoch and channel on its own. No cross-epoch statistics."""
    values = np.asarray(raw, dtype=np.float32)
    mean = values.mean(axis=-1, keepdims=True)
    std = values.std(axis=-1, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return ((values - mean) / std).astype(np.float32)


def load_raw_corpus(
    features_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, float]:
    folder = Path(features_dir)
    archive_path = folder / "features.npz"
    if not archive_path.is_file():
        raise ValueError(f"{archive_path} is missing. Run the feature export first.")
    archive = np.load(archive_path, allow_pickle=False)
    targets = np.asarray(archive["y"]).astype(str)
    subjects = np.asarray(archive["subjects"]).astype(str)

    raw_path = folder / "raw_epochs.npz"
    if not raw_path.is_file():
        raise ValueError(
            f"{raw_path} is missing. Re-run the export with --raw."
        )
    raw = np.asarray(np.load(raw_path, allow_pickle=False)["raw"])
    if len(raw) != len(targets):
        raise ValueError("The raw epoch count does not match the label count.")

    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    rate = float(meta.get("sampling_rate") or 0.0)
    if rate <= 0:
        raise ValueError("meta.json has no sampling rate. Re-export the features.")
    return raw, targets, subjects, meta, rate


def predict_proba(
    model: nn.Module, epochs: np.ndarray, *, batch_size: int = 256
) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(epochs), batch_size):
            block = torch.from_numpy(epochs[start : start + batch_size])
            outputs.append(torch.softmax(model(block), dim=1).numpy())
    return np.concatenate(outputs) if outputs else np.zeros((0, 0), dtype=np.float32)


def train_eegnet(
    raw: np.ndarray,
    targets: Sequence[str],
    subjects: Sequence[str],
    sampling_rate: float,
    *,
    labels: Sequence[str] | None = None,
    split: dict | None = None,
    config: EEGNetConfig = EEGNetConfig(),
    output_dir: Path | None = None,
    dataset_name: str = "",
    progress: Callable[[str], None] | None = print,
) -> dict:
    targets_array = np.asarray(targets).astype(str)
    subjects_array = np.asarray(subjects).astype(str)
    names = list(labels) if labels is not None else sorted(set(targets_array.tolist()))
    if len(names) < 2:
        raise ValueError("EEGNet needs at least two classes.")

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

    epochs = normalise_epochs(
        resample_epochs(raw, sampling_rate, config.target_rate)
    )
    if epochs.ndim != 3:
        raise ValueError("Raw epochs must have shape (epochs, channels, samples).")

    y = _label_indices(targets_array.tolist(), names)
    weights = _class_weights(y[masks["train"]], len(names))

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    # Small tensors run faster with a few CPU threads than with all of them.
    torch.set_num_threads(max(1, int(config.num_threads)))
    model = EEGNet(
        epochs.shape[1],
        epochs.shape[2],
        len(names),
        f1=config.f1,
        depth=config.depth,
        kernel_length=config.kernel_length,
        dropout=config.dropout,
    )
    optimiser = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loss_function = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

    x_train = torch.from_numpy(epochs[masks["train"]])
    y_train = torch.from_numpy(y[masks["train"]])

    best_state: dict | None = None
    best_score = -1.0
    best_epoch = 0
    since_best = 0
    epoch = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        order = torch.randperm(len(x_train))
        for start in range(0, len(order), config.batch_size):
            batch = order[start : start + config.batch_size]
            optimiser.zero_grad()
            loss = loss_function(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimiser.step()

        probabilities = predict_proba(model, epochs[masks["validation"]])
        predicted = np.asarray(names)[probabilities.argmax(axis=1)]
        score = balanced_accuracy(
            targets_array[masks["validation"]].tolist(),
            predicted.tolist(),
            names,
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
        probabilities = predict_proba(model, epochs[mask])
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
        "model": "EEGNet",
        "labels": names,
        "config": asdict(config),
        "input_shape": list(epochs.shape[1:]),
        "sampling_rate": float(sampling_rate),
        "train_samples": int(masks["train"].sum()),
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "split": split,
        "class_weights": {
            name: round(float(value), 6)
            for name, value in zip(names, weights, strict=True)
        },
        "validation": evaluate(masks["validation"], "validation"),
        "test": evaluate(masks["test"], "test"),
        "note": (
            "Test metrics come from held-out subjects only. This is a research "
            "model, not a clinical result."
        ),
    }

    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "labels": names,
                "input_shape": list(epochs.shape[1:]),
                "sampling_rate": float(sampling_rate),
                "target_rate": config.target_rate,
                "config": asdict(config),
            },
            output / "model.pt",
        )
        (output / "metrics.json").write_text(json.dumps(run, indent=2) + "\n")
        (output / "split.json").write_text(json.dumps(split, indent=2) + "\n")

    return run


def load_checkpoint(path: Path) -> tuple[EEGNet, dict]:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    channels, samples = checkpoint["input_shape"]
    model = EEGNet(
        int(channels),
        int(samples),
        len(checkpoint["labels"]),
        f1=int(config["f1"]),
        depth=int(config["depth"]),
        kernel_length=int(config["kernel_length"]),
        dropout=float(config["dropout"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def run_from_raw(
    features_dir: Path,
    output_dir: Path,
    *,
    config: EEGNetConfig = EEGNetConfig(),
    progress: Callable[[str], None] | None = print,
) -> dict:
    raw, targets, subjects, meta, rate = load_raw_corpus(features_dir)
    split_path = Path(features_dir) / "split.json"
    split = json.loads(split_path.read_text()) if split_path.is_file() else None
    return train_eegnet(
        raw,
        targets,
        subjects,
        rate,
        split=split,
        config=config,
        output_dir=output_dir,
        dataset_name=str(meta.get("dataset", "")),
        progress=progress,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train EEGNet on raw epochs.")
    parser.add_argument("--features", default="data/features/eegmat")
    parser.add_argument("--output", default="models/eegnet-eegmat")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-rate", type=float, default=128.0)
    args = parser.parse_args(argv)

    config = EEGNetConfig(
        epochs=args.epochs, seed=args.seed, target_rate=args.target_rate
    )
    try:
        run = run_from_raw(Path(args.features), Path(args.output), config=config)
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
