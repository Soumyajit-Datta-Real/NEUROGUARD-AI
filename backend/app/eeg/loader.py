"""EEG header reading with MNE-Python.

Only the header is read here (``preload=False``). The signal data is loaded
later, by the processing engine, and the stored file is never modified.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("ERROR")

TIME_COLUMN_NAMES = {"time", "timestamp", "time_s", "seconds", "sec", "t"}


class EegReadError(Exception):
    """The file is not a readable EEG recording."""


@dataclass(frozen=True)
class ChannelInfo:
    name: str
    kind: str
    unit: str | None = None
    sampling_frequency: float | None = None


@dataclass
class EegHeader:
    file_format: str
    sampling_frequency: float
    channel_count: int
    duration_seconds: float
    sample_count: int
    channels: list[ChannelInfo]
    variant: str | None = None
    recorded_at: datetime | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def channel_names(self) -> list[str]:
        return [c.name for c in self.channels]


def _clean(value: str) -> str:
    return value.strip().replace("\x00", "")


def detect_edf_variant(path: Path) -> str:
    """Return 'EDF+' or 'EDF' from the 44-byte reserved header field."""
    with path.open("rb") as handle:
        header = handle.read(256)
    if len(header) < 256:
        raise EegReadError("File is shorter than an EDF header (256 bytes).")
    if not header[:8].startswith(b"0"):
        raise EegReadError("Missing EDF version field. This is not an EDF file.")
    reserved = header[192:236].decode("latin-1", errors="replace")
    return "EDF+" if reserved.startswith("EDF+") else "EDF"


def _channel_warnings(channels: list[ChannelInfo]) -> list[str]:
    issues: list[str] = []
    names = [c.name for c in channels]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        issues.append(f"Duplicate channel names: {', '.join(duplicates)}.")
    if not any(c.kind == "eeg" for c in channels):
        issues.append("No channel was recognised as EEG. Check the montage.")
    non_eeg = [c.name for c in channels if c.kind not in {"eeg", "eog", "ecg", "emg", "misc"}]
    if non_eeg:
        issues.append(f"Unrecognised channel types: {', '.join(non_eeg)}.")
    rates = {round(c.sampling_frequency, 6) for c in channels if c.sampling_frequency}
    if len(rates) > 1:
        issues.append(
            "Channels have different sampling rates. Read the signal with a "
            "documented resampling step before analysis."
        )
    return issues


def read_edf_header(path: Path) -> EegHeader:
    """Read an EDF/EDF+ header with MNE. Raise EegReadError when malformed."""
    variant = detect_edf_variant(path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR", infer_types=True)
    except Exception as exc:  # MNE raises several unrelated types
        raise EegReadError(f"EDF header could not be parsed: {exc}") from exc

    info = raw.info
    sfreq = float(info["sfreq"])
    if sfreq <= 0 or not np.isfinite(sfreq):
        raise EegReadError("Recording reports an invalid sampling frequency.")

    n_times = int(raw.n_times)
    if n_times <= 0:
        raise EegReadError("Recording contains no samples.")

    # MNE keeps the raw EDF header here; it is the only place with the
    # per-channel sample counts that EDF+ allows to differ.
    extras: dict = {}
    raw_extras = getattr(raw, "_raw_extras", None)
    if raw_extras:
        extras = raw_extras[0]
    n_samps = extras.get("n_samps")
    n_records = extras.get("n_records")
    # MNE keeps the header unit strings on the raw object; the "units" entry
    # inside _raw_extras holds scale factors, not labels.
    original_units: dict[str, str] = getattr(raw, "_orig_units", {}) or {}
    duration = n_times / sfreq

    kinds = raw.get_channel_types()
    channels: list[ChannelInfo] = []
    for index, name in enumerate(raw.ch_names):
        channel_rate = sfreq
        if (
            n_samps is not None
            and n_records
            and index < len(n_samps)
            and duration > 0
        ):
            # EDF stores samples per data record. Total samples for the
            # channel divided by the recording duration gives its rate.
            channel_rate = float(n_samps[index]) * float(n_records) / duration
        unit = original_units.get(name) or None
        channels.append(
            ChannelInfo(
                name=_clean(name),
                kind=kinds[index],
                unit=unit,
                sampling_frequency=channel_rate,
            )
        )

    meas_date = info.get("meas_date")
    recorded_at = meas_date.replace(tzinfo=None) if meas_date else None

    return EegHeader(
        file_format=variant,
        sampling_frequency=sfreq,
        channel_count=len(channels),
        duration_seconds=n_times / sfreq,
        sample_count=n_times,
        channels=channels,
        variant=variant,
        recorded_at=recorded_at,
        warnings=_channel_warnings(channels),
    )


def read_csv_header(path: Path, sampling_rate: float | None) -> EegHeader:
    """Read a CSV time-series header. Metadata must come from the request."""
    import pandas as pd

    if sampling_rate is None or sampling_rate <= 0:
        raise EegReadError(
            "CSV uploads need a sampling_rate form field, in hertz."
        )

    try:
        preview = pd.read_csv(path, nrows=50)
    except Exception as exc:
        raise EegReadError(f"CSV could not be parsed: {exc}") from exc

    if preview.shape[1] < 2:
        raise EegReadError("CSV needs at least one time and one signal column.")

    first = str(preview.columns[0]).strip()
    has_time = first.lower() in TIME_COLUMN_NAMES
    signal_columns = list(preview.columns[1:] if has_time else preview.columns)

    numeric = preview[signal_columns].apply(lambda s: pd.to_numeric(s, errors="coerce"))
    if numeric.isna().all(axis=None):
        raise EegReadError("CSV signal columns contain no numeric samples.")
    if numeric.isna().any(axis=None):
        bad = [str(c) for c in signal_columns if numeric[c].isna().any()]
        raise EegReadError(f"CSV has non-numeric values in: {', '.join(bad)}.")

    # Count data rows without loading the whole table.
    with path.open("rb") as handle:
        rows = sum(1 for _ in handle) - 1
    if rows <= 0:
        raise EegReadError("CSV contains a header but no samples.")

    channels = [
        ChannelInfo(name=str(name), kind="eeg", unit=None, sampling_frequency=sampling_rate)
        for name in signal_columns
    ]
    warnings_list = [
        "CSV values are treated as the recording's own units. State the unit in "
        "your notes; the platform assumes no unit for CSV."
    ]
    if not has_time:
        warnings_list.append("No time column found. Samples are assumed evenly spaced.")

    return EegHeader(
        file_format="CSV",
        sampling_frequency=float(sampling_rate),
        channel_count=len(channels),
        duration_seconds=rows / float(sampling_rate),
        sample_count=rows,
        channels=channels,
        variant=None,
        recorded_at=None,
        warnings=warnings_list,
    )


def read_header(path: Path, extension: str, sampling_rate: float | None = None) -> EegHeader:
    if extension == ".edf":
        return read_edf_header(path)
    if extension == ".csv":
        return read_csv_header(path, sampling_rate)
    raise EegReadError(f"No reader for extension '{extension}'.")
