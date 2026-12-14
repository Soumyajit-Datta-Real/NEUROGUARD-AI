"""Build band-power feature files for the two Step 4 datasets.

Example commands::

    python -m app.ml.export eegmmidb --subjects 1 --runs 4,6
    python -m app.ml.export eegmat

Every run writes ``features.npz`` and ``meta.json``. The EEGMMIDB export also
writes a subject-wise ``split.json``. Feature values come only from the files
that were verified against a manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import mne
import numpy as np

from app.datasets import eegmat_labelled, eegmmidb
from app.datasets.download import sha256_of
from app.datasets.errors import DatasetError
from app.ml.features import (
    BAND_ORDER,
    EpochConfig,
    extract_features,
    filter_signal,
    window_onsets,
)
from app.ml.split import subject_split

mne.set_log_level("ERROR")

# EEGMMIDB is a 64-channel browsing recording with large blink and movement
# deflections. A 500 uV peak-to-peak limit keeps ordinary cue epochs and still
# drops extreme segments; the raw data here ranges about -400 to +600 uV.
EEGMMIDB_CONFIG = EpochConfig(notch_freq=60.0, ptp_limit_uv=500.0)
EEGMAT_CONFIG = EpochConfig(
    epoch_seconds=3.0,
    offset_seconds=0.0,
    low_cut=0.5,
    high_cut=45.0,
    notch_freq=50.0,
    overlap=0.5,
)


def _verify_manifest_file(path: Path, entries: dict[str, dict], key: str) -> None:
    entry = entries.get(key)
    if entry is None:
        raise DatasetError(f"{key} is not in the dataset manifest.")
    if sha256_of(path) != (entry["size_bytes"], entry["sha256"]):
        raise DatasetError(f"{key} does not match the manifest checksum.")


def _save(
    output_dir: Path,
    *,
    features: np.ndarray,
    labels: np.ndarray,
    subjects: np.ndarray,
    groups: np.ndarray,
    onsets: np.ndarray,
    channels: list[str],
    meta: dict,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "features.npz",
        X=features,
        y=labels,
        subjects=subjects,
        groups=groups,
        onsets=onsets,
        channels=np.asarray(channels),
        bands=np.asarray(BAND_ORDER),
    )
    (output_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def build_eegmmidb(
    dataset_dir: Path,
    output_dir: Path,
    *,
    subjects: Sequence[int] = (1,),
    runs: Sequence[int] = (4, 6),
    config: EpochConfig = EEGMMIDB_CONFIG,
    verify: bool = True,
    save_raw: bool = False,
    progress: Callable[[str], None] | None = print,
) -> dict:
    dataset = Path(dataset_dir)
    manifest = eegmmidb.load_manifest(dataset)
    entries = {
        entry["path"]: entry
        for entry in manifest.get("files", [])
        if isinstance(entry, dict) and "path" in entry
    }

    feature_blocks: list[np.ndarray] = []
    labels: list[str] = []
    subject_ids: list[str] = []
    run_ids: list[int] = []
    onset_values: list[float] = []
    raw_blocks: list[np.ndarray] = []
    sampling_rate_ref = 0.0
    files: list[dict] = []
    channels_ref: list[str] | None = None

    for subject in subjects:
        for run in runs:
            rel_path = eegmmidb.record_path(subject, run)
            path = dataset / rel_path
            if not path.is_file():
                raise DatasetError(f"{path} is missing. Download it first.")
            if verify:
                _verify_manifest_file(path, entries, rel_path)

            raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
            sampling_frequency = float(raw.info["sfreq"])
            if sampling_rate_ref == 0.0:
                sampling_rate_ref = sampling_frequency
            data = (raw.get_data() * 1e6).astype(np.float32)
            channels = [name.rstrip(".") for name in raw.ch_names]
            if channels_ref is None:
                channels_ref = channels
            elif channels != channels_ref:
                raise DatasetError("Channel names differ between EEGMMIDB files.")

            filtered = filter_signal(data, sampling_frequency, config)
            events = eegmmidb.labelled_events(eegmmidb.read_events(path), run)
            batch = extract_features(
                filtered,
                sampling_frequency,
                [event.onset for event in events],
                config,
                keep_epochs=save_raw,
            )
            kept_labels = [events[index].label for index in batch.indices]

            if len(batch.features):
                feature_blocks.append(batch.features)
            if save_raw and batch.epochs is not None:
                raw_blocks.append(batch.epochs.astype(np.float16))
            labels.extend(kept_labels)
            subject_ids.extend([f"S{subject:03d}"] * len(kept_labels))
            run_ids.extend([run] * len(kept_labels))
            onset_values.extend(batch.onsets.tolist())
            files.append(
                {
                    "path": rel_path,
                    "events": len(events),
                    "epochs": len(kept_labels),
                    "rejected": batch.rejected,
                    "reasons": batch.reasons,
                }
            )
            if progress:
                progress(
                    f"{rel_path}: {len(kept_labels)} epochs, {batch.rejected} rejected"
                )

    if not feature_blocks:
        raise DatasetError("No epoch survived artifact rejection. Check the input files.")

    # Split only the subjects that are in this feature file.
    split = subject_split(sorted({*subject_ids}))
    meta = {
        "dataset": "eegmmidb",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "channels": channels_ref,
        "bands": list(BAND_ORDER),
        "sampling_rate": sampling_rate_ref,
        "raw_epochs": save_raw,
        "label_rule": "T1/T2 cue labels mapped by run number, epochs start 0.5 s after the cue",
        "epochs": len(labels),
        "labels": sorted(set(labels)),
        "subjects": sorted({*subject_ids}),
        "runs": sorted({*run_ids}),
        "files": files,
        "split": split,
    }
    features = np.concatenate(feature_blocks).astype(np.float32)
    output = Path(output_dir)
    _save(
        output,
        features=features,
        labels=np.asarray(labels),
        subjects=np.asarray(subject_ids),
        groups=np.asarray(run_ids, dtype=np.int64),
        onsets=np.asarray(onset_values, dtype=np.float64),
        channels=list(channels_ref or []),
        meta=meta,
    )
    (output / "split.json").write_text(
        json.dumps(split, indent=2) + "\n", encoding="utf-8"
    )
    if save_raw and raw_blocks:
        np.savez(
            output / "raw_epochs.npz",
            raw=np.concatenate(raw_blocks).astype(np.float16),
        )
    return meta


def build_eegmat(
    labelled_dir: Path,
    output_dir: Path,
    *,
    subjects: Sequence[int] = tuple(range(eegmat_labelled.SUBJECT_COUNT)),
    config: EpochConfig = EEGMAT_CONFIG,
    verify: bool = True,
    save_raw: bool = False,
    progress: Callable[[str], None] | None = print,
) -> dict:
    dataset = Path(labelled_dir)
    manifest = eegmat_labelled.load_manifest(dataset)
    entries = {
        entry["file"]: entry
        for entry in manifest.get("files", [])
        if isinstance(entry, dict) and "file" in entry
    }

    feature_blocks: list[np.ndarray] = []
    labels: list[str] = []
    subject_ids: list[str] = []
    segments: list[int] = []
    onset_values: list[float] = []
    raw_blocks: list[np.ndarray] = []
    sampling_rate_ref = 0.0
    files: list[dict] = []
    channels_ref: list[str] | None = None

    for subject in subjects:
        for segment in (1, 2):
            name = eegmat_labelled.labelled_file(subject, segment)
            path = dataset / name
            if not path.is_file():
                raise DatasetError(f"{path} is missing. Download it first.")
            if verify:
                _verify_manifest_file(path, entries, name)

            recording = eegmat_labelled.load_labelled(dataset, subject, segment, verify=False)
            if channels_ref is None:
                channels_ref = recording.channels
            elif recording.channels != channels_ref:
                raise DatasetError("Channel names differ between eegmat files.")
            if sampling_rate_ref == 0.0:
                sampling_rate_ref = recording.sampling_rate

            filtered = filter_signal(
                recording.data, recording.sampling_rate, config
            )
            duration = recording.data.shape[1] / recording.sampling_rate
            onsets = window_onsets(duration, config.epoch_seconds, config.overlap)
            batch = extract_features(
                filtered,
                recording.sampling_rate,
                onsets,
                config,
                keep_epochs=save_raw,
            )

            count = len(batch.onsets)
            if len(batch.features):
                feature_blocks.append(batch.features)
            if save_raw and batch.epochs is not None:
                raw_blocks.append(batch.epochs.astype(np.float16))
            labels.extend([recording.label] * count)
            subject_ids.extend([recording.subject] * count)
            segments.extend([segment] * count)
            onset_values.extend(batch.onsets.tolist())
            files.append(
                {
                    "file": name,
                    "label": recording.label,
                    "epochs": count,
                    "rejected": batch.rejected,
                    "reasons": batch.reasons,
                }
            )
            if progress:
                progress(f"{name}: {count} epochs ({recording.label}), {batch.rejected} rejected")

    if not feature_blocks:
        raise DatasetError("No epoch survived artifact rejection. Check the input files.")

    split = subject_split(sorted({*subject_ids}))
    meta = {
        "dataset": "eegmat",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "channels": channels_ref,
        "bands": list(BAND_ORDER),
        "sampling_rate": sampling_rate_ref,
        "raw_epochs": save_raw,
        "label_rule": "segment 1 is rest, segment 2 is the mental-arithmetic task",
        "epochs": len(labels),
        "labels": sorted(set(labels)),
        "label_counts": {
            label: labels.count(label) for label in sorted(set(labels))
        },
        "subjects": sorted({*subject_ids}),
        "files": files,
        "split": split,
    }
    features = np.concatenate(feature_blocks).astype(np.float32)
    output = Path(output_dir)
    _save(
        output,
        features=features,
        labels=np.asarray(labels),
        subjects=np.asarray(subject_ids),
        groups=np.asarray(segments, dtype=np.int64),
        onsets=np.asarray(onset_values, dtype=np.float64),
        channels=list(channels_ref or []),
        meta=meta,
    )
    (output / "split.json").write_text(
        json.dumps(split, indent=2) + "\n", encoding="utf-8"
    )
    if save_raw and raw_blocks:
        np.savez(
            output / "raw_epochs.npz",
            raw=np.concatenate(raw_blocks).astype(np.float16),
        )
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export band-power features.")
    sub = parser.add_subparsers(dest="command", required=True)

    midb = sub.add_parser("eegmmidb", help="motor-imagery cues from EEGMMIDB")
    midb.add_argument("--dataset", default="data/eegmmidb")
    midb.add_argument("--output", default="data/features/eegmmidb")
    midb.add_argument("--subjects", default="1", help="1,2 or 1-5")
    midb.add_argument("--runs", default="4,6", help="4,6 or 4-14")
    midb.add_argument("--no-verify", action="store_true")
    midb.add_argument("--raw", action="store_true", help="also save raw epochs")

    mat = sub.add_parser("eegmat", help="rest against mental arithmetic")
    mat.add_argument("--dataset", default="data/eegmat/labelled")
    mat.add_argument("--output", default="data/features/eegmat")
    mat.add_argument("--subjects", default=f"0-{eegmat_labelled.SUBJECT_COUNT - 1}")
    mat.add_argument("--no-verify", action="store_true")
    mat.add_argument("--raw", action="store_true", help="also save raw epochs")

    args = parser.parse_args(argv)
    try:
        if args.command == "eegmmidb":
            subjects = tuple(eegmmidb.parse_id_list(args.subjects, eegmmidb.SUBJECTS, "subject"))
            runs = tuple(eegmmidb.parse_id_list(args.runs, eegmmidb.RUNS, "run"))
            meta = build_eegmmidb(
                Path(args.dataset),
                Path(args.output),
                subjects=subjects,
                runs=runs,
                verify=not args.no_verify,
                save_raw=args.raw,
            )
        else:
            from app.datasets.eegmat import parse_ids

            meta = build_eegmat(
                Path(args.dataset),
                Path(args.output),
                subjects=tuple(parse_ids(args.subjects)),
                verify=not args.no_verify,
                save_raw=args.raw,
            )
        print(
            f"{meta['dataset']}: {meta['epochs']} epochs, "
            f"labels {meta['labels']}, written to {args.output}"
        )
        return 0
    except (DatasetError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
