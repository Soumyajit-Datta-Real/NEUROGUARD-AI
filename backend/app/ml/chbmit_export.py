"""Band-power feature export for CHB-MIT seizure windows.

This runs on top of the verified data layer in ``app.datasets.chbmit``.
Example commands::

    python -m app.ml.chbmit_export --records chb02/chb02_16.edf
    python -m app.ml.chbmit_export --cases chb02

For each case the export writes under ``data/features/chbmit/<case>/``:

- ``features.npz``: X (windows x channels x 5 bands), y (seizure/background),
  subjects, groups (record path), onsets (window start in seconds),
  channels and bands.
- ``meta.json``: config, counts, per-record summaries and the patient split.
- ``split.json``: the patient-wise split for the cases in the file.

Feature windows follow ``chbmit.labelled_windows``: 2 s window, 1 s stride and
a 30 s guard by default. Every window is filtered (0.5-45 Hz band-pass and a
60 Hz notch) before the band powers are computed.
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

from app.datasets import chbmit
from app.datasets.errors import DatasetError
from app.ml.features import (
    BAND_ORDER,
    EpochConfig as FilterConfig,
    band_power_matrix,
    filter_signal,
)

LABELS = ("background", "seizure")


@dataclass(frozen=True)
class SeizureExportConfig:
    window_seconds: float = 2.0
    stride_seconds: float = 1.0
    guard_seconds: float = 30.0
    low_cut: float = 0.5
    high_cut: float = 45.0
    notch_freq: float | None = 60.0

    def __post_init__(self) -> None:
        # Reuse the window config checks from the data layer.
        chbmit.EpochConfig(self.window_seconds, self.stride_seconds, self.guard_seconds)
        if self.low_cut <= 0 or self.high_cut <= self.low_cut:
            raise ValueError("Filter cut-offs must satisfy 0 < low_cut < high_cut.")
        if self.notch_freq is not None and self.notch_freq <= 0:
            raise ValueError("notch_freq must be positive or None.")

    def window_config(self) -> chbmit.EpochConfig:
        return chbmit.EpochConfig(
            self.window_seconds, self.stride_seconds, self.guard_seconds
        )

    def filter_config(self) -> FilterConfig:
        return FilterConfig(
            epoch_seconds=self.window_seconds,
            offset_seconds=0.0,
            low_cut=self.low_cut,
            high_cut=self.high_cut,
            notch_freq=self.notch_freq,
        )


def _record_entries(dataset: Path) -> dict[str, list[str]]:
    manifest = chbmit.load_manifest(dataset)
    by_case: dict[str, list[str]] = {}
    for entry in manifest.get("files", []):
        if not isinstance(entry, dict) or entry.get("kind") != "record":
            continue
        rel_path = str(entry.get("path", ""))
        if not rel_path:
            continue
        by_case.setdefault(rel_path.split("/", 1)[0], []).append(rel_path)
    return {case: sorted(paths) for case, paths in by_case.items()}


def export_case(
    dataset_dir: Path = chbmit.DEFAULT_TARGET,
    output_root: Path = Path("data/features/chbmit"),
    case: str = "chb02",
    *,
    records: Sequence[str] | None = None,
    config: SeizureExportConfig = SeizureExportConfig(),
    verify: bool = True,
    progress: Callable[[str], None] | None = print,
) -> dict:
    """Export band-power features for the downloaded records of one case."""
    chbmit.validate_case(case)
    dataset = Path(dataset_dir)
    downloaded = _record_entries(dataset).get(case, [])

    if records is None:
        selected = list(downloaded)
    else:
        selected = sorted({chbmit.validate_record_path(rel) for rel in records})
        wrong_case = [rel for rel in selected if rel.split("/", 1)[0] != case]
        if wrong_case:
            raise DatasetError(f"Records {wrong_case} are not in case {case}.")
        missing = [rel for rel in selected if rel not in downloaded]
        if missing:
            raise DatasetError(
                f"Records {missing} are not downloaded in {dataset}. "
                "Run the CHB-MIT downloader first."
            )
    if not selected:
        raise DatasetError(
            f"No downloaded record for case {case} in {dataset}. "
            "Run the CHB-MIT downloader first."
        )

    features: list[np.ndarray] = []
    labels: list[str] = []
    groups: list[str] = []
    onsets: list[float] = []
    records_meta: list[dict] = []
    channels_ref: list[str] | None = None
    sampling_rate_ref = 0.0

    for rel_path in selected:
        recording = chbmit.load_recording(dataset, rel_path, verify=verify)
        if channels_ref is None:
            channels_ref = list(recording.channels)
        elif recording.channels != channels_ref:
            raise DatasetError(
                f"The channel list of {rel_path} differs from the first record "
                f"of {case}."
            )
        if sampling_rate_ref == 0.0:
            sampling_rate_ref = recording.sampling_rate
        elif not np.isclose(sampling_rate_ref, recording.sampling_rate):
            raise DatasetError(f"Sampling rates differ inside case {case}.")

        filtered = filter_signal(
            recording.data, recording.sampling_rate, config.filter_config()
        )
        windows = chbmit.labelled_windows(
            recording.duration_seconds, recording.seizures, config.window_config()
        )
        samples = int(round(config.window_seconds * recording.sampling_rate))
        total = filtered.shape[1]
        counts = {label: 0 for label in LABELS}
        for window in windows:
            first = int(round(window.start * recording.sampling_rate))
            last = first + samples
            if last > total:
                continue
            features.append(
                band_power_matrix(
                    filtered[:, first:last], recording.sampling_rate
                )
            )
            labels.append(window.label)
            groups.append(rel_path)
            onsets.append(float(window.start))
            counts[window.label] += 1

        records_meta.append(
            {
                "path": rel_path,
                "duration_seconds": round(recording.duration_seconds, 3),
                "seizures": [[item.start, item.end] for item in recording.seizures],
                "windows": counts,
            }
        )
        if progress:
            progress(
                f"{rel_path}: {counts['seizure']} seizure, "
                f"{counts['background']} background windows"
            )

    if not features:
        raise DatasetError(f"No window could be cut for case {case}.")

    feature_array = np.stack(features).astype(np.float32)
    label_array = np.asarray(labels)
    split = chbmit.patient_split([case])
    output = Path(output_root) / case
    output.mkdir(parents=True, exist_ok=True)

    meta = {
        "dataset": "chbmit",
        "case": case,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "bands": list(BAND_ORDER),
        "channels": channels_ref,
        "sampling_rate": sampling_rate_ref,
        "label_rule": (
            "window midpoint inside a seizure is seizure; within guard_seconds "
            "is skipped; elsewhere background"
        ),
        "epochs": len(labels),
        "labels": sorted(set(labels)),
        "label_counts": {label: labels.count(label) for label in LABELS},
        "subjects": [case],
        "records": records_meta,
        "split": split,
    }
    np.savez_compressed(
        output / "features.npz",
        X=feature_array,
        y=label_array,
        subjects=np.asarray([case] * len(labels)),
        groups=np.asarray(groups),
        onsets=np.asarray(onsets, dtype=np.float64),
        channels=np.asarray(channels_ref or []),
        bands=np.asarray(BAND_ORDER),
    )
    (output / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    (output / "split.json").write_text(
        json.dumps(split, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def export_cases(
    dataset_dir: Path = chbmit.DEFAULT_TARGET,
    output_root: Path = Path("data/features/chbmit"),
    *,
    cases: Sequence[str] = (),
    records: Sequence[str] = (),
    config: SeizureExportConfig = SeizureExportConfig(),
    verify: bool = True,
    progress: Callable[[str], None] | None = print,
) -> dict[str, dict]:
    """Export one or more cases. ``records`` limits a case to chosen records."""
    whole_cases = sorted({chbmit.validate_case(case) for case in cases})
    record_lists: dict[str, list[str]] = {}
    for rel_path in records:
        path = chbmit.validate_record_path(rel_path)
        case = path.split("/", 1)[0]
        if case in whole_cases:
            continue  # the whole case already includes this record
        record_lists.setdefault(case, []).append(path)

    targets: list[tuple[str, list[str] | None]] = [
        (case, None) for case in whole_cases
    ]
    targets.extend(
        (case, sorted(set(paths))) for case, paths in sorted(record_lists.items())
    )
    if not targets:
        raise DatasetError("Give at least one case (--cases) or record (--records).")

    results: dict[str, dict] = {}
    for case, chosen in targets:
        results[case] = export_case(
            dataset_dir,
            output_root,
            case,
            records=chosen,
            config=config,
            verify=verify,
            progress=progress,
        )
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export band-power features for CHB-MIT seizure windows."
    )
    parser.add_argument("--dataset", default=str(chbmit.DEFAULT_TARGET))
    parser.add_argument("--output", default="data/features/chbmit")
    parser.add_argument("--cases", default="", help="for example chb02 or chb01-chb03")
    parser.add_argument(
        "--records",
        default="",
        help="relative paths, for example chb02/chb02_16.edf",
    )
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args(argv)

    try:
        cases = chbmit.parse_case_list(args.cases) if args.cases else []
        records = [token.strip() for token in args.records.split(",") if token.strip()]
        results = export_cases(
            Path(args.dataset),
            Path(args.output),
            cases=cases,
            records=records,
            verify=not args.no_verify,
        )
    except (DatasetError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for case, meta in results.items():
        counts = meta["label_counts"]
        print(
            f"{case}: {meta['epochs']} windows "
            f"({counts['seizure']} seizure, {counts['background']} background), "
            f"written to {Path(args.output) / case}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
