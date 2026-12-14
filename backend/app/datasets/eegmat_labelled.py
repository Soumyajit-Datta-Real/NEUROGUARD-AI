"""Labelled rest/task recordings from PhysioNet's eegmat dataset.

Each subject has two EDF files: ``_1`` is the resting-state recording and
``_2`` is the mental-arithmetic task. This module downloads them with checksum
verification and loads one labelled recording at a time.

The EDF files store 21 signals: the 19 documented EEG channels, one linked-ear
reference channel (``A2-A1``) and one ECG channel. ``load_labelled`` keeps only
the 19 documented EEG channels, in the published order. The ECG signal is not
EEG and must not become a model feature.

The Kaggle CSV copy has no labels. These EDF files are the label source.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import mne
import numpy as np

from app.datasets.download import download_file, fetch_text, parse_sha256sums, sha256_of
from app.datasets.eegmat import CHANNELS as DOCUMENTED_CHANNELS
from app.datasets.errors import ChecksumError, DatasetError

mne.set_log_level("ERROR")

DATASET_NAME = "EEG During Mental Arithmetic Tasks (eegmat)"
SOURCE_URL = "https://physionet.org/content/eegmat/1.0.0/"
BASE_URL = "https://physionet.org/files/eegmat/1.0.0"
LICENSE = "Open Data Commons Attribution License v1.0"
MANIFEST_FILE = "manifest.json"
SUM_FILE = "SHA256SUMS.txt"
DEFAULT_TARGET = Path("data/eegmat/labelled")
SUBJECT_COUNT = 36
SEGMENTS = {1: "rest", 2: "task"}
LABELS = ("rest", "task")


@dataclass(frozen=True)
class LabelledRecording:
    subject: str
    segment: int
    label: str
    sampling_rate: float
    channels: list[str]
    data: np.ndarray  # channels x samples, microvolts, float32


def labelled_file(subject: int, segment: int) -> str:
    if not 0 <= subject < SUBJECT_COUNT:
        raise DatasetError(f"Subject must be between 0 and {SUBJECT_COUNT - 1}.")
    if segment not in SEGMENTS:
        raise DatasetError("Segment must be 1 (rest) or 2 (task).")
    return f"Subject{subject:02d}_{segment}.edf"


def label_of(segment: int) -> str:
    if segment not in SEGMENTS:
        raise DatasetError("Segment must be 1 (rest) or 2 (task).")
    return SEGMENTS[segment]


def load_checksums(
    target_dir: Path, *, base_url: str = BASE_URL, timeout: float = 120
) -> dict[str, str]:
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    local = target / SUM_FILE
    if not local.is_file() or local.stat().st_size == 0:
        local.write_text(
            fetch_text(f"{base_url.rstrip('/')}/{SUM_FILE}", timeout=timeout),
            encoding="utf-8",
        )
    checksums = parse_sha256sums(local.read_text(encoding="utf-8", errors="replace"))
    if not checksums:
        raise DatasetError(f"{local} holds no checksums.")
    return checksums


def load_manifest(target_dir: Path) -> dict:
    path = Path(target_dir) / MANIFEST_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{path} is not valid JSON: {exc}") from exc
    return data if isinstance(data, dict) else {}


def _entry(path: Path, subject: int, segment: int) -> dict:
    size, digest = sha256_of(path)
    return {
        "file": path.name,
        "subject": f"Subject{subject:02d}",
        "segment": segment,
        "label": label_of(segment),
        "size_bytes": size,
        "sha256": digest,
        "verified": True,
    }


def download_labelled(
    target_dir: Path = DEFAULT_TARGET,
    *,
    subjects: Sequence[int] = range(SUBJECT_COUNT),
    base_url: str = BASE_URL,
    force: bool = False,
    timeout: float = 120,
    progress: Callable[[str], None] | None = print,
) -> dict:
    """Download both recordings of each subject and verify every checksum."""
    target = Path(target_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    checksums = load_checksums(target, base_url=base_url, timeout=timeout)

    manifest = load_manifest(target)
    entries: dict[str, dict] = {
        entry["file"]: entry
        for entry in manifest.get("files", [])
        if isinstance(entry, dict) and "file" in entry
    }

    def say(message: str) -> None:
        if progress is not None:
            progress(message)

    for subject in subjects:
        for segment in (1, 2):
            name = labelled_file(subject, segment)
            expected = checksums.get(name)
            if expected is None:
                raise DatasetError(f"{name} is not listed in {SUM_FILE}.")
            destination = target / name
            if destination.is_file() and not force:
                size, digest = sha256_of(destination)
                if digest == expected:
                    entries[name] = _entry(destination, subject, segment)
                    say(f"verified {name}")
                    continue
                say(f"mismatch {name}: downloading again")
            size, digest = download_file(
                f"{base_url.rstrip('/')}/{name}",
                destination,
                expected_sha256=expected,
                timeout=timeout,
            )
            entries[name] = _entry(destination, subject, segment)
            say(f"saved    {name} ({size} bytes)")

    payload = {
        "dataset": DATASET_NAME,
        "source": SOURCE_URL,
        "license": LICENSE,
        "labels": list(LABELS),
        "label_rule": "segment 1 is rest, segment 2 is the mental-arithmetic task",
        "channels": list(DOCUMENTED_CHANNELS),
        "channel_note": (
            "The EDF files store 21 signals. Only the 19 documented EEG channels "
            "are loaded; the A2-A1 reference and the ECG signal are dropped."
        ),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "file_count": len(entries),
        "total_bytes": sum(int(entry["size_bytes"]) for entry in entries.values()),
        "files": [entries[name] for name in sorted(entries)],
    }
    (target / MANIFEST_FILE).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return load_manifest(target)


def verify_manifest(target_dir: Path = DEFAULT_TARGET) -> dict:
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
        if digest != entry.get("sha256") or size != entry.get("size_bytes"):
            failed.append({"file": name, "sha256": digest, "size_bytes": size})
    return {
        "checked": checked,
        "ok": checked - len(failed),
        "failed": failed,
        "missing": missing,
    }


def load_labelled(
    target_dir: Path = DEFAULT_TARGET,
    subject: int = 0,
    segment: int = 1,
    *,
    verify: bool = True,
) -> LabelledRecording:
    target = Path(target_dir)
    name = labelled_file(subject, segment)
    path = target / name
    if not path.is_file():
        raise DatasetError(f"{path} is missing. Run the labelled downloader first.")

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

    try:
        raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    except Exception as exc:
        raise DatasetError(f"Could not read {name}: {exc}") from exc

    # Keep the 19 documented EEG channels only. The stored files also hold a
    # linked-ear reference channel and an ECG channel.
    available: dict[str, int] = {}
    for index, stored_name in enumerate(raw.ch_names):
        clean = stored_name.removeprefix("EEG ").strip()
        if clean in DOCUMENTED_CHANNELS and clean not in available:
            available[clean] = index
    missing = [channel for channel in DOCUMENTED_CHANNELS if channel not in available]
    if missing:
        raise DatasetError(f"{name} is missing EEG channels: {', '.join(missing)}.")

    indices = [available[channel] for channel in DOCUMENTED_CHANNELS]
    data = (raw.get_data(picks=indices) * 1e6).astype(np.float32)
    return LabelledRecording(
        subject=f"Subject{subject:02d}",
        segment=segment,
        label=label_of(segment),
        sampling_rate=float(raw.info["sfreq"]),
        channels=list(DOCUMENTED_CHANNELS),
        data=data,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download the labelled PhysioNet eegmat rest/task EDF files."
    )
    parser.add_argument("--target", default=str(DEFAULT_TARGET))
    parser.add_argument("--subjects", default=f"0-{SUBJECT_COUNT - 1}")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.verify_only:
            report = verify_manifest(Path(args.target))
            print(
                f"checked {report['checked']} files, {report['ok']} ok, "
                f"{len(report['failed'])} changed, {len(report['missing'])} missing"
            )
            return 0 if not report["failed"] and not report["missing"] else 1

        subjects: list[int] = []
        for token in args.subjects.split(","):
            token = token.strip()
            if not token:
                continue
            if "-" in token:
                first, last = token.split("-", 1)
                subjects.extend(range(int(first), int(last) + 1))
            else:
                subjects.append(int(token))
        manifest = download_labelled(
            Path(args.target), subjects=subjects, force=args.force
        )
        print(
            f"{manifest['file_count']} files in {Path(args.target) / MANIFEST_FILE} "
            f"({manifest['total_bytes']} bytes)"
        )
        return 0
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
