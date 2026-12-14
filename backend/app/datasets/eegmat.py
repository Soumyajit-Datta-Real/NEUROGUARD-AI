"""Mental-arithmetic EEG dataset (eegmat), Kaggle CSV copy.

The CSV files come from the Kaggle dataset `amananandrai/complete-eeg-dataset`,
which is a CSV conversion of PhysioNet's "EEG During Mental Arithmetic Tasks"
(eegmat 1.0.0). This module downloads the Kaggle copy, verifies every file with
a recorded SHA-256 and loads one subject.

What the files are:

- 36 files, ``s00.csv`` to ``s35.csv``, one per subject.
- 19 columns, in the order of ``CHANNELS``. The files have **no header row**.
- Values are already filtered and cleaned (the Kaggle page says ICA was used).
- 500 samples per second, about 62 s per file.

What the files are not:

- There is **no label column**. The Kaggle copy does not say which segment or
  class a file holds, and the Kaggle page states no license. So the files cannot
  train a supervised classifier on their own and are treated as unlabeled data.
- Supervised rest-versus-task labels exist only in the original PhysioNet
  dataset, where each subject has ``_1`` (rest) and ``_2`` (task) recordings.
  Add those files if a labeled task is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from app.datasets.errors import ChecksumError, DatasetError

DATASET_NAME = "Complete EEG dataset (Kaggle) - eegmat mental arithmetic"
KAGGLE_SLUG = "amananandrai/complete-eeg-dataset"
DATASET_URL = "https://www.kaggle.com/datasets/amananandrai/complete-eeg-dataset"
ORIGINAL_URL = "https://physionet.org/content/eegmat/1.0.0/"
KAGGLE_LICENSE = "Unknown: the Kaggle page states no license"
ORIGINAL_LICENSE = "Open Data Commons Attribution License v1.0 (PhysioNet eegmat)"
DEFAULT_TARGET = Path("data/eegmat")
MANIFEST_FILE = "manifest.json"
SAMPLING_RATE = 500.0
SUBJECT_COUNT = 36
CHUNK_SIZE = 1024 * 1024

CHANNELS: tuple[str, ...] = (
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "F7",
    "F8",
    "T3",
    "T4",
    "C3",
    "C4",
    "T5",
    "T6",
    "P3",
    "P4",
    "O1",
    "O2",
    "Fz",
    "Cz",
    "Pz",
)

LABEL_NOTE = (
    "The CSV files have no header and no label column. They cannot train a "
    "supervised model by themselves. Use the PhysioNet eegmat rest/task files "
    "when labels are needed."
)


@dataclass(frozen=True)
class SubjectData:
    subject: str
    sampling_rate: float
    channels: list[str]
    data: np.ndarray  # channels x samples, float32

    @property
    def sample_count(self) -> int:
        return int(self.data.shape[1])

    @property
    def duration_seconds(self) -> float:
        return self.sample_count / self.sampling_rate


def subject_file(index: int) -> str:
    if not 0 <= index < SUBJECT_COUNT:
        raise DatasetError(f"Subject index must be between 0 and {SUBJECT_COUNT - 1}.")
    return f"s{index:02d}.csv"


def sha256_of(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def count_rows(path: Path) -> int:
    with Path(path).open("rb") as handle:
        return sum(1 for line in handle if line.strip())


def load_manifest(target_dir: Path) -> dict:
    path = Path(target_dir) / MANIFEST_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise DatasetError(f"{path} does not hold a manifest object.")
    return data


def _entry(path: Path) -> dict:
    size, digest = sha256_of(path)
    return {
        "file": path.name,
        "subject": path.stem,
        "sampling_rate": SAMPLING_RATE,
        "channels": list(CHANNELS),
        "row_count": count_rows(path),
        "size_bytes": size,
        "sha256": digest,
        "verified": True,
        "labels": "none",
    }


def import_dataset(
    source_dir: Path,
    target_dir: Path,
    *,
    force: bool = False,
    progress: Callable[[str], None] | None = print,
) -> dict:
    """Copy the 36 CSVs into the dataset folder and write a verified manifest."""
    source = Path(source_dir)
    target = Path(target_dir).expanduser().resolve()
    files = sorted(source.glob("s*.csv"))
    if len(files) != SUBJECT_COUNT:
        raise DatasetError(
            f"Expected {SUBJECT_COUNT} CSV files in {source}, found {len(files)}."
        )
    expected_names = {subject_file(index) for index in range(SUBJECT_COUNT)}
    found_names = {path.name for path in files}
    if found_names != expected_names:
        missing = sorted(expected_names - found_names)
        raise DatasetError(f"Subject files are missing: {', '.join(missing)}.")

    target.mkdir(parents=True, exist_ok=True)
    entries: dict[str, dict] = {}
    for path in files:
        destination = target / path.name
        if destination.is_file() and not force:
            if sha256_of(destination) == sha256_of(path):
                entries[path.name] = _entry(destination)
                if progress:
                    progress(f"verified {path.name}")
                continue
        destination.write_bytes(path.read_bytes())
        entries[path.name] = _entry(destination)
        if progress:
            progress(f"copied   {path.name} ({entries[path.name]['size_bytes']} bytes)")

    payload = {
        "dataset": DATASET_NAME,
        "source": DATASET_URL,
        "source_slug": KAGGLE_SLUG,
        "original_dataset": ORIGINAL_URL,
        "license": KAGGLE_LICENSE,
        "original_license": ORIGINAL_LICENSE,
        "sampling_rate": SAMPLING_RATE,
        "channels": list(CHANNELS),
        "label_note": LABEL_NOTE,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "file_count": len(entries),
        "total_bytes": sum(int(entry["size_bytes"]) for entry in entries.values()),
        "files": [entries[name] for name in sorted(entries)],
    }
    (target / MANIFEST_FILE).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return load_manifest(target)


def download_dataset(
    target_dir: Path = DEFAULT_TARGET,
    *,
    force: bool = False,
    progress: Callable[[str], None] | None = print,
) -> dict:
    """Fetch the Kaggle copy with kagglehub, then import it into the target."""
    try:
        import kagglehub
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise DatasetError(
            "kagglehub is not installed. Run: pip install kagglehub"
        ) from exc

    if progress:
        progress(f"downloading {KAGGLE_SLUG} with kagglehub")
    try:
        source = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    except Exception as exc:  # kagglehub raises several unrelated types
        raise DatasetError(
            f"Kaggle download failed: {exc}. If Kaggle asks for a login, set up "
            "a Kaggle API token, or download the dataset by hand and use "
            "import_dataset()."
        ) from exc
    return import_dataset(source, target_dir, force=force, progress=progress)


def verify_manifest(target_dir: Path) -> dict:
    """Re-hash every file in the manifest."""
    target = Path(target_dir)
    manifest = load_manifest(target)
    checked = 0
    failed: list[dict] = []
    missing: list[str] = []

    for entry in manifest.get("files", []):
        name = str(entry.get("file", ""))
        if not name:
            continue
        path = target / name
        if not path.is_file():
            missing.append(name)
            continue
        checked += 1
        size, digest = sha256_of(path)
        rows = count_rows(path)
        if (
            digest != entry.get("sha256")
            or size != entry.get("size_bytes")
            or rows != entry.get("row_count")
        ):
            failed.append(
                {"file": name, "sha256": digest, "size_bytes": size, "row_count": rows}
            )

    return {
        "checked": checked,
        "ok": checked - len(failed),
        "failed": failed,
        "missing": missing,
    }


def load_subject(target_dir: Path = DEFAULT_TARGET, index: int = 0, *, verify: bool = True) -> SubjectData:
    """Load one subject. Column names come from the documented channel order."""
    target = Path(target_dir)
    name = subject_file(index)
    path = target / name
    if not path.is_file():
        raise DatasetError(f"{path} is missing. Run the downloader first.")

    manifest = load_manifest(target)
    if verify and manifest:
        entry = next(
            (item for item in manifest.get("files", []) if item.get("file") == name), None
        )
        if entry is None:
            raise DatasetError(f"{name} is not listed in {target / MANIFEST_FILE}.")
        size, digest = sha256_of(path)
        if (size, digest) != (entry.get("size_bytes"), entry.get("sha256")):
            raise ChecksumError(f"{name} does not match its manifest checksum.")

    frame = pd.read_csv(path, header=None)
    if frame.shape[1] != len(CHANNELS):
        raise DatasetError(
            f"{name} has {frame.shape[1]} columns; expected {len(CHANNELS)}."
        )
    values = np.ascontiguousarray(frame.to_numpy(dtype=np.float32).T)
    return SubjectData(
        subject=path.stem,
        sampling_rate=SAMPLING_RATE,
        channels=list(CHANNELS),
        data=values,
    )


def parse_ids(text: str) -> list[int]:
    values: list[int] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            if "-" in token:
                first, last = token.split("-", 1)
                values.extend(range(int(first), int(last) + 1))
            else:
                values.append(int(token))
        except ValueError as exc:
            raise DatasetError(f"Could not read subject list '{text}'.") from exc
    return values


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download the Kaggle mental-arithmetic EEG CSVs and verify them."
    )
    parser.add_argument("--target", default=str(DEFAULT_TARGET))
    parser.add_argument("--source", help="use a local folder that already holds s00..s35.csv")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--inspect", default="", help="subject indexes to describe, e.g. 0,1-3")
    args = parser.parse_args(argv)

    try:
        if args.verify_only:
            report = verify_manifest(Path(args.target))
            print(
                f"checked {report['checked']} files, {report['ok']} ok, "
                f"{len(report['failed'])} changed, {len(report['missing'])} missing"
            )
            for item in report["failed"]:
                print(f"changed {item['file']}")
            for name in report["missing"]:
                print(f"missing {name}")
            return 0 if not report["failed"] and not report["missing"] else 1

        if args.inspect:
            for index in parse_ids(args.inspect):
                subject = load_subject(Path(args.target), index)
                print(
                    f"{subject.subject}: {len(subject.channels)} channels, "
                    f"{subject.sample_count} samples, "
                    f"{subject.duration_seconds:.1f} s at {subject.sampling_rate:g} Hz"
                )
            return 0

        if args.source:
            manifest = import_dataset(Path(args.source), Path(args.target), force=args.force)
        else:
            manifest = download_dataset(Path(args.target), force=args.force)
        print(
            f"{manifest['file_count']} files in {Path(args.target) / MANIFEST_FILE} "
            f"({manifest['total_bytes']} bytes)"
        )
        print(f"labels: {manifest['label_note']}")
        return 0
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
