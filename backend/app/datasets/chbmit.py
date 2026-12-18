"""CHB-MIT Scalp EEG Database: download, labels, loading, epoching and splits.

Dataset facts (checked against PhysioNet version 1.0.0):

- 24 cases, ``chb01`` to ``chb24``, in folders of the same name.
- 686 EDF records listed in ``RECORDS``. ``RECORDS-WITH-SEIZURES`` lists 141 of
  them; 139 are unique records and 2 lines are the ``_16`` / ``_16+`` pair of
  case chb02.
- Each case has ``chbNN/chbNN-summary.txt``. It lists the montage and, for
  every record it names, the file start and end time and the seizure start and
  end times in seconds from the start of the file. Some records have more than
  one seizure (for example ``chb06_01.edf`` has three).
- All 24 summaries list 198 seizures in total. The sum of the
  ``Number of Seizures in File`` values is 198, and every listed seizure has a
  start and an end.
- Case ``chb24`` summary names only its 12 seizure records. 10 other chb24
  records are in ``RECORDS`` but not in its summary, so their seizure labels
  are not explicit. ``load_recording`` refuses them instead of guessing.
- Case ``chb21`` is the same patient as ``chb01``, recorded 1.5 years later.
  Patient-wise splits merge these two cases into one patient.
- Signals are sampled at 256 Hz. Most records have 23 EEG channels. A few
  carry extra ECG or VNS signals, and some carry dummy channels named ``-``.
  Non-EEG channels are dropped on load.

Labels come from the summary files. The ``.edf.seizures`` files are binary
WFDB annotations and are not used here.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import mne
import numpy as np

from app.datasets.download import (
    download_file,
    fetch_bytes,
    parse_sha256sums,
    sha256_of,
)
from app.datasets.errors import ChecksumError, DatasetError
from app.ml.split import subject_split

mne.set_log_level("ERROR")

DATASET_NAME = "CHB-MIT Scalp EEG Database"
DATASET_VERSION = "1.0.0"
SOURCE_URL = "https://physionet.org/content/chbmit/1.0.0/"
BASE_URL = "https://physionet.org/files/chbmit/1.0.0"
LICENSE = "Open Data Commons Attribution License v1.0"
SUM_FILE = "SHA256SUMS.txt"
MANIFEST_FILE = "manifest.json"
RECORDS_FILE = "RECORDS"
SEIZURES_FILE = "RECORDS-WITH-SEIZURES"
INDEX_FILES = (RECORDS_FILE, SEIZURES_FILE)
DEFAULT_TARGET = Path("data/chbmit")

CASES = tuple(f"chb{index:02d}" for index in range(1, 25))
# Case chb21 is the same patient as chb01, recorded 1.5 years later.
CASE_PATIENT = {case: ("chb01" if case == "chb21" else case) for case in CASES}

# Extra signals that are not EEG. Dummy channels are named "-".
NON_EEG_MARKERS = ("ECG", "EKG", "VNS")
# After MNE reads the file, dummy '-' channels can be '--0', '.-1' and so on.
DUMMY_CHANNEL_RE = re.compile(r"^[.\-]+\d*$")

RECORD_PATH_RE = re.compile(r"^(chb\d{2})/(chb\d{2}[a-z]?_\d{2}\+?\.edf)$")
SUMMARY_RECORD_RE = re.compile(r"^(chb\d{2})[a-z]?_\d{2}\+?\.edf$", re.IGNORECASE)
SEIZURE_LINE_RE = re.compile(
    r"Seizure(?:\s+\d+)?\s+(Start|End) Time:\s*(\d+)\s*seconds?", re.IGNORECASE
)
FILE_START_RE = re.compile(r"File Start Time:\s*(\S+)")
FILE_END_RE = re.compile(r"File End Time:\s*(\S+)")
SEIZURE_COUNT_RE = re.compile(r"Number of Seizures in File:\s*(\d+)")


# ---------------------------------------------------------------------------
# Names, checksums, manifest
# ---------------------------------------------------------------------------


def validate_case(case: str) -> str:
    if case not in CASES:
        raise DatasetError(f"Case must be between chb01 and chb24, got '{case}'.")
    return case


def summary_path(case: str) -> str:
    validate_case(case)
    return f"{case}/{case}-summary.txt"


def validate_record_path(rel_path: str) -> str:
    match = RECORD_PATH_RE.match(str(rel_path).strip())
    if (
        not match
        or match.group(1) not in CASES
        or match.group(1) != match.group(2)[:5]
    ):
        raise DatasetError(
            f"Record path '{rel_path}' does not look like chb01/chb01_03.edf."
        )
    return rel_path.strip()


def patient_of(case: str) -> str:
    """Patient id for a case. chb01 and chb21 are the same patient."""
    return CASE_PATIENT[validate_case(case)]


def _fetch_with_retry(
    url: str, *, timeout: float = 120, attempts: int = 3, retry_delay: float = 2.0
) -> bytes:
    last_error: DatasetError | None = None
    for attempt in range(max(1, attempts)):
        try:
            return fetch_bytes(url, timeout=timeout)
        except DatasetError as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(retry_delay * (attempt + 1))
    raise last_error or DatasetError(f"Could not download {url}.")


def load_checksums(
    target_dir: Path, *, base_url: str = BASE_URL, timeout: float = 120
) -> dict[str, str]:
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    local = target / SUM_FILE
    if not local.is_file() or local.stat().st_size == 0:
        content = _fetch_with_retry(
            f"{base_url.rstrip('/')}/{SUM_FILE}", timeout=timeout
        )
        if not content:
            raise DatasetError(f"Downloaded {SUM_FILE} is empty.")
        local.write_bytes(content)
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
    if not isinstance(data, dict):
        raise DatasetError(f"{path} does not hold a manifest object.")
    return data


def _write_manifest(target: Path, entries: dict[str, dict], *, base_url: str) -> Path:
    payload = {
        "dataset": DATASET_NAME,
        "version": DATASET_VERSION,
        "source": SOURCE_URL,
        "license": LICENSE,
        "base_url": base_url,
        "checksum_file": SUM_FILE,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "file_count": len(entries),
        "total_bytes": sum(int(item["size_bytes"]) for item in entries.values()),
        "files": [entries[path] for path in sorted(entries)],
    }
    path = target / MANIFEST_FILE
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _entry(rel_path: str, kind: str, size: int, digest: str, **extra: object) -> dict:
    entry = {
        "path": rel_path,
        "kind": kind,
        "size_bytes": int(size),
        "sha256": digest,
        "verified": True,
    }
    entry.update(extra)
    return entry


def _ensure_checked_file(
    target: Path,
    rel_path: str,
    checksums: dict[str, str],
    *,
    base_url: str,
    timeout: float,
    force: bool,
    say: Callable[[str], None],
) -> tuple[int, str]:
    """Download one file, or reuse the local copy when its checksum matches."""
    expected = checksums.get(rel_path)
    if expected is None:
        raise DatasetError(
            f"{rel_path} is not listed in {SUM_FILE}. The dataset version may have changed."
        )
    destination = target / rel_path

    if destination.is_file() and not force:
        size, digest = sha256_of(destination)
        if digest == expected:
            say(f"verified {rel_path} ({size} bytes)")
            return size, digest
        say(f"mismatch {rel_path}: local file differs, downloading again")

    size, digest = download_file(
        f"{base_url.rstrip('/')}/{rel_path}",
        destination,
        expected_sha256=expected,
        timeout=timeout,
    )
    say(f"saved    {rel_path} ({size} bytes)")
    return size, digest


def download_records(
    target_dir: Path = DEFAULT_TARGET,
    *,
    cases: Sequence[str] = (),
    records: Sequence[str] = (),
    base_url: str = BASE_URL,
    force: bool = False,
    timeout: float = 120,
    progress: Callable[[str], None] | None = print,
) -> dict:
    """Download records and the summaries that hold their seizure labels.

    Give ``cases`` to fetch every record of a case, or ``records`` with relative
    paths such as ``chb01/chb01_03.edf``. The summary of every touched case and
    the three index files are always downloaded and verified.
    """
    target = Path(target_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)

    def say(message: str) -> None:
        if progress is not None:
            progress(message)

    checksums = load_checksums(target, base_url=base_url, timeout=timeout)
    manifest = load_manifest(target)
    entries: dict[str, dict] = {
        entry["path"]: entry
        for entry in manifest.get("files", [])
        if isinstance(entry, dict) and "path" in entry
    }

    for name in INDEX_FILES:
        size, digest = _ensure_checked_file(
            target,
            name,
            checksums,
            base_url=base_url,
            timeout=timeout,
            force=force,
            say=say,
        )
        entries[name] = _entry(name, "index", size, digest)

    all_records = [
        line.strip()
        for line in (target / RECORDS_FILE).read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    ]
    seizure_records = {
        line.strip()
        for line in (target / SEIZURES_FILE)
        .read_text(encoding="utf-8", errors="replace")
        .splitlines()
        if line.strip()
    }
    record_set = set(all_records)

    requested: list[str] = []
    for case in cases:
        validate_case(case)
        selected = [path for path in all_records if path.startswith(f"{case}/")]
        if not selected:
            raise DatasetError(f"{RECORDS_FILE} lists no records for case {case}.")
        requested.extend(selected)
    for rel_path in records:
        path = validate_record_path(rel_path)
        if path not in record_set:
            raise DatasetError(f"{path} is not listed in {RECORDS_FILE}.")
        requested.append(path)

    if not requested:
        raise DatasetError("Give at least one case (--cases) or record (--records).")
    requested = sorted(set(requested))
    touched_cases = sorted({path.split("/", 1)[0] for path in requested})

    for case in touched_cases:
        rel_path = summary_path(case)
        size, digest = _ensure_checked_file(
            target,
            rel_path,
            checksums,
            base_url=base_url,
            timeout=timeout,
            force=force,
            say=say,
        )
        entries[rel_path] = _entry(rel_path, "summary", size, digest, case=case)

    for rel_path in requested:
        case = rel_path.split("/", 1)[0]
        size, digest = _ensure_checked_file(
            target,
            rel_path,
            checksums,
            base_url=base_url,
            timeout=timeout,
            force=force,
            say=say,
        )
        entries[rel_path] = _entry(
            rel_path,
            "record",
            size,
            digest,
            case=case,
            in_seizure_list=rel_path in seizure_records,
        )
        # Keep the manifest current so a long download can be checked.
        _write_manifest(target, entries, base_url=base_url)

    _write_manifest(target, entries, base_url=base_url)
    return load_manifest(target)


def verify_manifest(target_dir: Path = DEFAULT_TARGET) -> dict:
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


# ---------------------------------------------------------------------------
# Seizure labels from the case summary
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Seizure:
    start: float
    end: float


@dataclass(frozen=True)
class FileSummary:
    file: str
    start_time: str | None
    end_time: str | None
    seizures: tuple[Seizure, ...]


def parse_summary(text: str, case: str) -> dict[str, FileSummary]:
    """Read one chbNN-summary.txt and return entries keyed by file name.

    Each entry holds the recorded start and end clock times and the seizure
    intervals in seconds from the start of that file.
    """
    validate_case(case)
    blocks: list[list[str]] = []
    current: list[str] | None = None
    for line in text.splitlines():
        if line.strip().startswith("File Name:"):
            if current is not None:
                blocks.append(current)
            current = [line]
        elif current is not None:
            current.append(line)
    if current is not None:
        blocks.append(current)

    result: dict[str, FileSummary] = {}
    for block in blocks:
        first = block[0].split("File Name:", 1)[1].strip()
        name = first.split()[0] if first else ""
        if not name:
            raise DatasetError(f"{case}: a File Name line has no file name.")
        if name in result:
            raise DatasetError(f"{case}: {name} appears twice in the summary.")

        start_match = None
        end_match = None
        declared: int | None = None
        pending_start: float | None = None
        seizures: list[Seizure] = []
        for line in block[1:]:
            stripped = line.strip()
            if stripped.startswith("File Start Time:"):
                match = FILE_START_RE.search(stripped)
                start_match = match.group(1) if match else None
            elif stripped.startswith("File End Time:"):
                match = FILE_END_RE.search(stripped)
                end_match = match.group(1) if match else None
            elif stripped.startswith("Number of Seizures in File:"):
                match = SEIZURE_COUNT_RE.search(stripped)
                declared = int(match.group(1)) if match else 0
            else:
                match = SEIZURE_LINE_RE.search(stripped)
                if match is None:
                    continue
                kind, value = match.group(1).lower(), float(match.group(2))
                if kind == "start":
                    if pending_start is not None:
                        raise DatasetError(
                            f"{case}/{name}: seizure start without an end before it."
                        )
                    pending_start = value
                else:
                    if pending_start is None:
                        raise DatasetError(
                            f"{case}/{name}: seizure end without a start before it."
                        )
                    if value <= pending_start:
                        raise DatasetError(
                            f"{case}/{name}: seizure end {value} is not after start {pending_start}."
                        )
                    seizures.append(Seizure(pending_start, value))
                    pending_start = None

        if pending_start is not None:
            raise DatasetError(f"{case}/{name}: seizure start without an end.")
        if declared is not None and declared != len(seizures):
            raise DatasetError(
                f"{case}/{name}: summary says {declared} seizures but lists {len(seizures)}."
            )
        if declared is None and seizures:
            raise DatasetError(f"{case}/{name}: seizures are listed without a count.")
        result[name] = FileSummary(
            file=name,
            start_time=start_match,
            end_time=end_match,
            seizures=tuple(seizures),
        )
    if not result:
        raise DatasetError(f"{case}: no file entries found in the summary.")
    return result


def _verify_in_manifest(target: Path, rel_path: str, manifest: dict) -> None:
    if not manifest:
        return
    entry = next(
        (
            item
            for item in manifest.get("files", [])
            if isinstance(item, dict) and item.get("path") == rel_path
        ),
        None,
    )
    if entry is None:
        raise DatasetError(f"{rel_path} is not listed in {target / MANIFEST_FILE}.")
    path = target / rel_path
    size, digest = sha256_of(path)
    if (size, digest) != (entry.get("size_bytes"), entry.get("sha256")):
        raise ChecksumError(f"{rel_path} does not match its manifest checksum.")


def load_summary(
    target_dir: Path = DEFAULT_TARGET, case: str = "chb01", *, verify: bool = True
) -> dict[str, FileSummary]:
    target = Path(target_dir)
    rel_path = summary_path(case)
    path = target / rel_path
    if not path.is_file():
        raise DatasetError(f"{path} is missing. Run the downloader for {case} first.")
    if verify:
        _verify_in_manifest(target, rel_path, load_manifest(target))
    return parse_summary(path.read_text(encoding="utf-8", errors="replace"), case)


def summary_annotations(
    dataset_dir: Path, file_name: str, *, case: str | None = None
) -> list[dict[str, object]]:
    """Return seizure annotations for one CHB-MIT record from its summary file."""
    name = Path(file_name).name
    match = SUMMARY_RECORD_RE.fullmatch(name)
    if match is None:
        raise DatasetError(
            "The recording filename is not a CHB-MIT record name (expected chbNN_MM.edf)."
        )
    resolved = validate_case((case or match.group(1)).lower())
    if match.group(1).lower() != resolved:
        raise DatasetError(
            f"The recording filename {name} does not belong to case {resolved}."
        )
    path = Path(dataset_dir) / resolved / f"{resolved}-summary.txt"
    if not path.is_file():
        raise DatasetError(f"CHB-MIT summary file not found: {path}")
    entries = parse_summary(
        path.read_text(encoding="utf-8", errors="replace"), resolved
    )
    entry = entries.get(name)
    if entry is None:
        raise DatasetError(f"{name} is not listed in {path.name}.")
    return [
        {
            "onset": float(item.start),
            "duration": float(item.end - item.start),
            "end": float(item.end),
            "description": "Seizure",
            "source": "chbmit-summary",
        }
        for item in entry.seizures
    ]


# ---------------------------------------------------------------------------
# Recording loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Recording:
    case: str
    file: str
    path: str  # relative path, for example chb02/chb02_16.edf
    sampling_rate: float
    channels: list[str]
    data: np.ndarray  # channels x samples, microvolts, float32
    seizures: tuple[Seizure, ...]

    @property
    def duration_seconds(self) -> float:
        return self.data.shape[1] / self.sampling_rate


def select_eeg_channels(channel_names: Sequence[str]) -> tuple[list[int], list[str]]:
    """Indices and names of the EEG channels. Drops dummies, ECG/EKG and VNS signals.

    CHB-MIT stores dummy channels named ``-``. MNE makes duplicate names unique
    by adding a suffix, so they arrive as ``--0``, ``.-1`` and similar. Those
    names match ``DUMMY_CHANNEL_RE``.
    """
    indices: list[int] = []
    names: list[str] = []
    for index, stored in enumerate(channel_names):
        clean = str(stored).strip().rstrip(".")
        upper = clean.upper()
        if not clean or DUMMY_CHANNEL_RE.match(clean) or any(
            marker in upper for marker in NON_EEG_MARKERS
        ):
            continue
        indices.append(index)
        names.append(clean)
    if not indices:
        raise DatasetError("No EEG channel was found in the recording.")
    return indices, names


def load_channels(
    target_dir: Path = DEFAULT_TARGET,
    rel_path: str = "chb01/chb01_03.edf",
) -> list[str]:
    """Read only the EDF header and return the EEG channel names."""
    target = Path(target_dir)
    rel_path = validate_record_path(rel_path)
    path = target / rel_path
    if not path.is_file():
        raise DatasetError(f"{path} is missing. Run the downloader first.")
    try:
        raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    except Exception as exc:  # MNE raises several unrelated types
        raise DatasetError(f"Could not read {rel_path}: {exc}") from exc
    _, channels = select_eeg_channels(raw.ch_names)
    return channels


def load_recording(
    target_dir: Path = DEFAULT_TARGET,
    rel_path: str = "chb01/chb01_03.edf",
    *,
    verify: bool = True,
) -> Recording:
    """Load one EDF record in microvolts with its seizure intervals in seconds."""
    target = Path(target_dir)
    rel_path = validate_record_path(rel_path)
    path = target / rel_path
    if not path.is_file():
        raise DatasetError(f"{path} is missing. Run the downloader first.")
    manifest = load_manifest(target)
    if verify:
        _verify_in_manifest(target, rel_path, manifest)

    case, file_name = rel_path.split("/", 1)
    summary = load_summary(target, case, verify=verify)
    if file_name not in summary:
        raise DatasetError(
            f"{rel_path} is not listed in {case}/{case}-summary.txt, so its seizure "
            "labels are not explicit. The loader does not guess them."
        )

    try:
        raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    except Exception as exc:  # MNE raises several unrelated types
        raise DatasetError(f"Could not read {rel_path}: {exc}") from exc

    indices, channels = select_eeg_channels(raw.ch_names)
    data = (raw.get_data(picks=indices) * 1e6).astype(np.float32)
    sampling_rate = float(raw.info["sfreq"])
    duration = data.shape[1] / sampling_rate

    seizures = tuple(summary[file_name].seizures)
    for seizure in seizures:
        if seizure.end > duration + 1.0:
            raise DatasetError(
                f"{rel_path}: seizure end {seizure.end:.1f} s is beyond the recording "
                f"length {duration:.1f} s."
            )

    return Recording(
        case=case,
        file=file_name,
        path=rel_path,
        sampling_rate=sampling_rate,
        channels=channels,
        data=data,
        seizures=seizures,
    )


# ---------------------------------------------------------------------------
# Epoching around events
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpochConfig:
    window_seconds: float = 2.0
    stride_seconds: float = 1.0
    guard_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        if self.stride_seconds <= 0:
            raise ValueError("stride_seconds must be positive.")
        if self.stride_seconds > self.window_seconds:
            raise ValueError("stride_seconds must not be larger than window_seconds.")
        if self.guard_seconds < 0:
            raise ValueError("guard_seconds must not be negative.")


@dataclass(frozen=True)
class LabelledWindow:
    start: float
    stop: float
    label: str  # "seizure" or "background"
    seizure_index: int | None = None


@dataclass(frozen=True)
class EpochSet:
    epochs: np.ndarray  # epochs x channels x samples, microvolts, float32
    labels: list[str]
    starts: list[float]
    seizure_indices: list[int | None]


def labelled_windows(
    duration_seconds: float,
    seizures: Sequence[Seizure],
    config: EpochConfig = EpochConfig(),
) -> list[LabelledWindow]:
    """Cut fixed windows and label each one from the seizure intervals.

    The window midpoint decides the label:

    - inside a seizure interval: ``seizure``;
    - outside every seizure but within ``guard_seconds`` of one: skipped,
      because the change from background to seizure is not sharp;
    - everywhere else: ``background``.

    Windows that would run past the end of the recording are not cut.
    """
    if duration_seconds < 0:
        raise ValueError("duration_seconds must not be negative.")
    for seizure in seizures:
        if seizure.start < 0 or seizure.end <= seizure.start:
            raise ValueError(f"Invalid seizure interval: {seizure}.")
    if duration_seconds < config.window_seconds:
        return []

    windows: list[LabelledWindow] = []
    index = 0
    while True:
        start = index * config.stride_seconds
        stop = start + config.window_seconds
        if stop > duration_seconds + 1e-9:
            break
        midpoint = (start + stop) / 2.0
        label = "background"
        seizure_index: int | None = None
        for position, seizure in enumerate(seizures):
            if seizure.start <= midpoint < seizure.end:
                label = "seizure"
                seizure_index = position
                break
        if label == "background":
            in_guard = any(
                seizure.start - config.guard_seconds
                <= midpoint
                <= seizure.end + config.guard_seconds
                for seizure in seizures
            )
            if in_guard:
                index += 1
                continue
        windows.append(
            LabelledWindow(
                start=start,
                stop=stop,
                label=label,
                seizure_index=seizure_index,
            )
        )
        index += 1
    return windows


def build_epochs(
    recording: Recording,
    config: EpochConfig = EpochConfig(),
    *,
    labels: Sequence[str] = ("seizure", "background"),
) -> EpochSet:
    """Cut epochs from one loaded recording and attach window labels.

    ``labels`` selects which windows to return. Use ``("seizure",)`` on a long
    record to keep the result small.
    """
    wanted = set(labels)
    unknown = wanted - {"seizure", "background"}
    if unknown:
        raise ValueError(f"Unknown labels: {sorted(unknown)}.")
    windows = [
        window
        for window in labelled_windows(
            recording.duration_seconds, recording.seizures, config
        )
        if window.label in wanted
    ]

    samples = int(round(config.window_seconds * recording.sampling_rate))
    total = recording.data.shape[1]
    chosen: list[LabelledWindow] = []
    blocks: list[np.ndarray] = []
    for window in windows:
        first = int(round(window.start * recording.sampling_rate))
        last = first + samples
        if last > total:
            continue
        chosen.append(window)
        blocks.append(recording.data[:, first:last].astype(np.float32, copy=True))

    if not blocks:
        return EpochSet(
            epochs=np.zeros(
                (0, recording.data.shape[0], samples), dtype=np.float32
            ),
            labels=[],
            starts=[],
            seizure_indices=[],
        )
    return EpochSet(
        epochs=np.stack(blocks).astype(np.float32),
        labels=[window.label for window in chosen],
        starts=[window.start for window in chosen],
        seizure_indices=[window.seizure_index for window in chosen],
    )


# ---------------------------------------------------------------------------
# Patient-wise split
# ---------------------------------------------------------------------------


def patient_split(
    cases: Sequence[str],
    *,
    seed: int = 42,
    fractions: Sequence[float] = (0.8, 0.1, 0.1),
) -> dict:
    """Split cases by patient. chb01 and chb21 always stay together."""
    unique_cases = sorted({validate_case(case) for case in cases})
    if not unique_cases:
        raise ValueError("No cases were given.")
    patients = sorted({patient_of(case) for case in unique_cases})
    base = subject_split(patients, seed=seed, fractions=fractions)

    case_partitions = {
        "train": [case for case in unique_cases if patient_of(case) in set(base["train"])],
        "validation": [
            case for case in unique_cases if patient_of(case) in set(base["validation"])
        ],
        "test": [case for case in unique_cases if patient_of(case) in set(base["test"])],
    }
    return {
        "unit": "patient",
        "seed": base["seed"],
        "fractions": base["fractions"],
        "counts": dict(base["counts"]),
        "train": base["train"],
        "validation": base["validation"],
        "test": base["test"],
        "cases": case_partitions,
        "patient_of": {case: patient_of(case) for case in unique_cases},
    }


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _case_number(token: str) -> int:
    text = token.strip().lower()
    if text.startswith("chb"):
        text = text[3:]
    try:
        return int(text)
    except ValueError as exc:
        raise DatasetError(f"Could not read case '{token}'.") from exc


def parse_case_list(text: str) -> list[str]:
    """Parse a case list such as ``chb01-chb03`` or ``1-3,chb05``."""
    cases: set[str] = set()
    for token in text.replace(" ", "").split(","):
        if not token:
            continue
        if "-" in token:
            first, last = token.split("-", 1)
            low, high = _case_number(first), _case_number(last)
            if high < low:
                raise DatasetError(f"Case range '{token}' runs backwards.")
            numbers = range(low, high + 1)
        else:
            numbers = [_case_number(token)]
        for number in numbers:
            if not 1 <= number <= len(CASES):
                raise DatasetError(
                    f"Case number {number} is not between 1 and {len(CASES)}."
                )
            cases.add(f"chb{number:02d}")
    if not cases:
        raise DatasetError("No case was given.")
    return sorted(cases)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download CHB-MIT records with seizure-label summaries and verify "
            "them against SHA256SUMS.txt. Downloading a whole case is about "
            "1.5 GB; give --records for a small verified subset."
        )
    )
    parser.add_argument("--target", default=str(DEFAULT_TARGET))
    parser.add_argument("--cases", default="", help="for example chb01 or chb01-chb03")
    parser.add_argument(
        "--records",
        default="",
        help="relative paths, for example chb01/chb01_03.edf,chb02/chb02_16.edf",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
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

        cases = parse_case_list(args.cases) if args.cases else []
        records = [token.strip() for token in args.records.split(",") if token.strip()]
        manifest = download_records(
            target, cases=cases, records=records, force=args.force
        )
        print(
            f"{manifest['file_count']} files in {target / MANIFEST_FILE} "
            f"({manifest['total_bytes']} bytes)"
        )
        return 0
    except (DatasetError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
