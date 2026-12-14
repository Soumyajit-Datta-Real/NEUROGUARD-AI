"""EEGMMIDB download, checksum verification and annotation reading.

The dataset is not bundled and is never committed. The downloader keeps files
outside the repository by default (`backend/data/eegmmidb`) and writes a
manifest that records the checksum of every file it verified.

Annotation codes come from the EDF+ annotation channel. Their meaning depends
on the run number, so every label goes through ``describe_run``:

- runs 3, 4, 7, 8, 11, 12: ``T1`` left fist, ``T2`` right fist
- runs 5, 6, 9, 10, 13, 14: ``T1`` both fists, ``T2`` both feet
- odd runs are real movement, even runs are imagined movement
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

import mne

from app.datasets.download import (
    download_file,
    fetch_bytes,
    parse_sha256sums,
    sha256_of,
)
from app.datasets.errors import ChecksumError, DatasetError

mne.set_log_level("ERROR")

DATASET_NAME = "EEG Motor Movement/Imagery Dataset"
DATASET_VERSION = "1.0.0"
SOURCE_URL = "https://physionet.org/content/eegmmidb/1.0.0/"
BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0"
LICENSE = "Open Data Commons Attribution License v1.0"
SUM_FILE = "SHA256SUMS.txt"
MANIFEST_FILE = "manifest.json"
DEFAULT_TARGET = Path("data/eegmmidb")
USER_AGENT = "NEUROGUARD-AI/0.1 (research EEG downloader)"

SUBJECTS = tuple(range(1, 110))
RUNS = tuple(range(1, 15))
CHUNK_SIZE = 1024 * 1024

BASELINE_RUNS = {1: "eyes_open", 2: "eyes_closed"}
FIST_RUNS = {3, 4, 7, 8, 11, 12}
HAND_FOOT_RUNS = {5, 6, 9, 10, 13, 14}


@dataclass(frozen=True)
class RunTask:
    run: int
    family: str  # baseline | fist | hand_foot
    mode: str  # baseline | actual | imagined
    t1_label: str | None
    t2_label: str | None
    description: str


@dataclass(frozen=True)
class Event:
    onset: float
    duration: float
    code: str


@dataclass(frozen=True)
class LabelledEvent:
    onset: float
    duration: float
    code: str
    label: str
    run: int


def describe_run(run: int) -> RunTask:
    """Return the task of one run, including what T1 and T2 mean in it."""
    if run in BASELINE_RUNS:
        eyes = "open" if run == 1 else "closed"
        return RunTask(
            run=run,
            family="baseline",
            mode="baseline",
            t1_label=None,
            t2_label=None,
            description=f"Baseline recording with eyes {eyes}",
        )
    if run in FIST_RUNS:
        mode = "actual" if run % 2 == 1 else "imagined"
        return RunTask(
            run=run,
            family="fist",
            mode=mode,
            t1_label="left_fist",
            t2_label="right_fist",
            description=f"{mode.capitalize()} left and right fist movement",
        )
    if run in HAND_FOOT_RUNS:
        mode = "actual" if run % 2 == 1 else "imagined"
        return RunTask(
            run=run,
            family="hand_foot",
            mode=mode,
            t1_label="both_fists",
            t2_label="both_feet",
            description=f"{mode.capitalize()} both fists and both feet movement",
        )
    raise DatasetError(f"Run number must be between 1 and 14, got {run}.")


def validate_subject(subject: int) -> int:
    if subject not in SUBJECTS:
        raise DatasetError(f"Subject number must be between 1 and 109, got {subject}.")
    return subject


def record_path(subject: int, run: int) -> str:
    """Relative path of one recording inside the dataset, e.g. S007/S007R04.edf."""
    validate_subject(subject)
    describe_run(run)
    return f"S{subject:03d}/S{subject:03d}R{run:02d}.edf"


def read_events(edf_path: Path) -> list[Event]:
    """Read the EDF+ annotation channel and return every event in file order."""
    path = Path(edf_path)
    if not path.is_file():
        raise DatasetError(f"Recording does not exist: {path}")
    try:
        annotations = mne.read_annotations(path)
    except Exception as exc:  # MNE raises several unrelated types
        raise DatasetError(f"Annotations could not be read from {path.name}: {exc}") from exc

    events = [
        Event(onset=float(onset), duration=float(duration), code=str(code).strip().upper())
        for onset, duration, code in zip(
            annotations.onset, annotations.duration, annotations.description, strict=False
        )
        if str(code).strip()
    ]
    return events


def labelled_events(
    events: Iterable[Event], run: int, *, include_rest: bool = False
) -> list[LabelledEvent]:
    """Map T1/T2 codes to task labels for this run. Other codes are skipped."""
    task = describe_run(run)
    mapping: dict[str, str] = {}
    if task.t1_label:
        mapping["T1"] = task.t1_label
    if task.t2_label:
        mapping["T2"] = task.t2_label
    if include_rest:
        mapping["T0"] = "rest"

    labelled = [
        LabelledEvent(
            onset=event.onset,
            duration=event.duration,
            code=event.code,
            label=mapping[event.code],
            run=run,
        )
        for event in events
        if event.code in mapping
    ]
    return sorted(labelled, key=lambda event: event.onset)


def checksum_file(target_dir: Path, *, base_url: str = BASE_URL, timeout: float = 120) -> Path:
    """Return the local SHA256SUMS.txt, downloading it once when it is missing."""
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    local = target / SUM_FILE
    if local.is_file() and local.stat().st_size > 0:
        return local
    content = fetch_bytes(f"{base_url.rstrip('/')}/{SUM_FILE}", timeout)
    if not content:
        raise DatasetError(f"Downloaded {SUM_FILE} is empty.")
    local.write_bytes(content)
    return local


def load_checksums(target_dir: Path, *, base_url: str = BASE_URL, timeout: float = 120) -> dict[str, str]:
    path = checksum_file(target_dir, base_url=base_url, timeout=timeout)
    checksums = parse_sha256sums(path.read_text(encoding="utf-8", errors="replace"))
    if not checksums:
        raise DatasetError(f"{path} holds no checksums.")
    return checksums


def download_file(
    url: str, destination: Path, *, expected_sha256: str, timeout: float = 120
) -> tuple[int, str]:
    """Stream one file, verify its checksum, then move it into place."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    part.unlink(missing_ok=True)

    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    size = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, part.open("wb") as handle:
            while chunk := response.read(CHUNK_SIZE):
                size += len(chunk)
                digest.update(chunk)
                handle.write(chunk)
        actual = digest.hexdigest()
        if size == 0:
            raise DatasetError(f"{url} returned an empty file.")
        if actual != expected_sha256.lower():
            raise ChecksumError(
                f"Checksum mismatch for {destination.name}: got {actual}, "
                f"expected {expected_sha256}."
            )
        part.replace(destination)
        return size, actual
    except urllib.error.URLError as exc:
        raise DatasetError(f"Could not download {url}: {exc.reason}") from exc
    finally:
        part.unlink(missing_ok=True)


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


def _entry(rel_path: str, subject: int, run: int, size: int, digest: str) -> dict:
    task = describe_run(run)
    return {
        "path": rel_path,
        "subject": f"S{subject:03d}",
        "run": run,
        "task": {"family": task.family, "mode": task.mode},
        "size_bytes": size,
        "sha256": digest,
        "verified": True,
    }


def write_manifest(target_dir: Path, entries: dict[str, dict], *, base_url: str) -> Path:
    target = Path(target_dir)
    payload = {
        "dataset": DATASET_NAME,
        "version": DATASET_VERSION,
        "source": SOURCE_URL,
        "license": LICENSE,
        "base_url": base_url,
        "checksum_file": SUM_FILE,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "file_count": len(entries),
        "total_bytes": sum(int(entry["size_bytes"]) for entry in entries.values()),
        "files": [entries[path] for path in sorted(entries)],
    }
    path = target / MANIFEST_FILE
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def download_records(
    target_dir: Path,
    *,
    subjects: Sequence[int] = SUBJECTS,
    runs: Sequence[int] = RUNS,
    base_url: str = BASE_URL,
    force: bool = False,
    timeout: float = 120,
    progress: Callable[[str], None] | None = print,
) -> dict:
    """Download and verify the requested records. Write the manifest as we go."""
    target = Path(target_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    checksums = load_checksums(target, base_url=base_url, timeout=timeout)

    manifest = load_manifest(target)
    entries: dict[str, dict] = {
        entry["path"]: entry
        for entry in manifest.get("files", [])
        if isinstance(entry, dict) and "path" in entry
    }

    def say(message: str) -> None:
        if progress is not None:
            progress(message)

    for subject in subjects:
        validate_subject(subject)
        for run in runs:
            rel_path = record_path(subject, run)
            expected = checksums.get(rel_path)
            if expected is None:
                raise DatasetError(
                    f"{rel_path} is not listed in {SUM_FILE}. The dataset version may have changed."
                )
            destination = target / rel_path

            if destination.is_file() and not force:
                size, digest = sha256_of(destination)
                if digest == expected:
                    entries[rel_path] = _entry(rel_path, subject, run, size, digest)
                    say(f"verified {rel_path} ({size} bytes)")
                    continue
                say(f"mismatch {rel_path}: local file differs, downloading again")

            size, digest = download_file(
                f"{base_url.rstrip('/')}/{rel_path}",
                destination,
                expected_sha256=expected,
                timeout=timeout,
            )
            entries[rel_path] = _entry(rel_path, subject, run, size, digest)
            write_manifest(target, entries, base_url=base_url)
            say(f"saved    {rel_path} ({size} bytes)")

    write_manifest(target, entries, base_url=base_url)
    return load_manifest(target)


def verify_manifest(target_dir: Path) -> dict:
    """Re-hash every file in the manifest. Return what passed and what did not."""
    target = Path(target_dir)
    manifest = load_manifest(target)
    checked = 0
    failed: list[dict] = []
    missing: list[str] = []

    for entry in manifest.get("files", []):
        rel_path = str(entry.get("path", ""))
        if not rel_path:
            continue
        path = target / rel_path
        if not path.is_file():
            missing.append(rel_path)
            continue
        checked += 1
        size, digest = sha256_of(path)
        if digest != entry.get("sha256") or size != entry.get("size_bytes"):
            failed.append({"path": rel_path, "sha256": digest, "size_bytes": size})

    return {
        "checked": checked,
        "ok": checked - len(failed),
        "failed": failed,
        "missing": missing,
    }


def parse_id_list(text: str, allowed: Sequence[int], name: str) -> list[int]:
    values: set[int] = set()
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            if "-" in token:
                first, last = token.split("-", 1)
                numbers = range(int(first), int(last) + 1)
            else:
                numbers = [int(token)]
        except ValueError as exc:
            raise DatasetError(f"Could not read {name} list '{text}'.") from exc
        for number in numbers:
            if number not in allowed:
                raise DatasetError(
                    f"{name} {number} is not between {allowed[0]} and {allowed[-1]}."
                )
            values.add(number)
    if not values:
        raise DatasetError(f"No {name} was given.")
    return sorted(values)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download EEGMMIDB records and verify them against SHA256SUMS.txt."
    )
    parser.add_argument("--target", default=str(DEFAULT_TARGET), help="dataset folder")
    parser.add_argument("--subjects", default="1", help="for example 1,2,3 or 1-5")
    parser.add_argument("--runs", default="1-14", help="for example 4,6 or 1-14")
    parser.add_argument("--all", action="store_true", help="all 109 subjects (3.4 GB)")
    parser.add_argument("--force", action="store_true", help="download again even if the checksum matches")
    parser.add_argument("--verify-only", action="store_true", help="check the manifest, download nothing")
    args = parser.parse_args(argv)

    target = Path(args.target)
    try:
        if args.verify_only:
            report = verify_manifest(target)
            print(
                f"checked {report['checked']} files, {report['ok']} ok, "
                f"{len(report['failed'])} changed, {len(report['missing'])} missing"
            )
            for item in report["failed"]:
                print(f"changed {item['path']}")
            for path in report["missing"]:
                print(f"missing {path}")
            return 0 if not report["failed"] and not report["missing"] else 1

        subjects = SUBJECTS if args.all else tuple(parse_id_list(args.subjects, SUBJECTS, "subject"))
        runs = tuple(parse_id_list(args.runs, RUNS, "run"))
        manifest = download_records(
            target,
            subjects=subjects,
            runs=runs,
            force=args.force,
        )
        print(
            f"{manifest['file_count']} files in {target / MANIFEST_FILE} "
            f"({manifest['total_bytes']} bytes)"
        )
        return 0
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
