"""Band-power feature export for CHB-MIT seizure windows.

This runs on top of the verified data layer in ``app.datasets.chbmit``.
Example commands::

    python -m app.ml.chbmit_export --records chb02/chb02_16.edf
    python -m app.ml.chbmit_export --cases chb02

For each case the export writes under ``data/features/chbmit/<case>/``:

- ``features.npz``: X (windows x channels x 10 features), y
  (seizure/background), subjects, groups (record path), onsets (window start
  in seconds), channels, bands, and per-record norm_groups, norm_median and
  norm_scale for robust per-recording normalisation over all clean windows.
- ``meta.json``: config, counts, per-record summaries and the patient split.
- ``split.json``: the patient-wise split for the cases in the file.

Feature windows follow ``chbmit.labelled_windows``: 2 s window, 1 s stride and
a 30 s guard by default. Every window is filtered (0.5-45 Hz band-pass and a
60 Hz notch) before the band powers are computed.

Window features come from ``app.ml.seizure_features`` and are shared with
inference. Each kept window holds band powers for the 2 s window and for an
8 s context window, so X has shape windows x channels x 10. Before a window is
kept, flat-channel and high-amplitude artifact checks run on the filtered
window; every rejected window is counted with its reason in ``meta.json``.
Per-recording robust normalisation is applied later by the training and
inference code on the stored raw band powers, not in this export.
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
from app.ml.features import BAND_ORDER, filter_signal
from app.ml.features import EpochConfig as FilterConfig
from app.ml.seizure_features import (
    BandPowerCache,
    SeizureFeatureConfig,
    normalisation_stats,
    window_artifact_reason,
    window_features,
)

LABELS = ("background", "seizure")

# Channels the seizure model uses. A record must hold every one of them to be
# exported; this rejects records with a different (for example referential)
# montage instead of guessing a channel mapping.
MODEL_CHANNELS: tuple[str, ...] = (
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
    "FP2-F8",
    "F8-T8",
    "P8-O2",
    "FZ-CZ",
    "CZ-PZ",
)


@dataclass(frozen=True)
class SeizureExportConfig:
    window_seconds: float = 2.0
    stride_seconds: float = 1.0
    guard_seconds: float = 30.0
    low_cut: float = 0.5
    high_cut: float = 45.0
    notch_freq: float | None = 60.0
    context_seconds: float = 8.0
    normalisation: str = "per_recording_robust_z"
    artifact_flat_std_uv: float = 0.05
    artifact_ptp_limit_uv: float = 2000.0

    def __post_init__(self) -> None:
        # Reuse the window config checks from the data layer.
        chbmit.EpochConfig(self.window_seconds, self.stride_seconds, self.guard_seconds)
        if self.low_cut <= 0 or self.high_cut <= self.low_cut:
            raise ValueError("Filter cut-offs must satisfy 0 < low_cut < high_cut.")
        if self.notch_freq is not None and self.notch_freq <= 0:
            raise ValueError("notch_freq must be positive or None.")
        # Validate the shared feature settings as well.
        self.feature_config()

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

    def feature_config(self) -> SeizureFeatureConfig:
        return SeizureFeatureConfig(
            window_seconds=self.window_seconds,
            context_seconds=self.context_seconds,
            normalisation=self.normalisation,
            flat_std_uv=self.artifact_flat_std_uv,
            ptp_limit_uv=self.artifact_ptp_limit_uv,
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

    compatible: list[tuple[str, list[str]]] = []
    skipped_records: list[dict[str, str]] = []
    for rel_path in selected:
        channels = chbmit.load_channels(dataset, rel_path)
        missing = [name for name in MODEL_CHANNELS if name not in channels]
        if missing:
            skipped_records.append(
                {
                    "path": rel_path,
                    "reason": (
                        "channel list lacks model channels: " + ", ".join(missing)
                    ),
                }
            )
            continue
        compatible.append((rel_path, channels))
    if not compatible:
        raise DatasetError(
            f"No record of case {case} holds the model channel list."
        )
    shared = set(compatible[0][1])
    for _, channels in compatible[1:]:
        shared &= set(channels)
    channels_ref = [name for name in compatible[0][1] if name in shared]

    feature_cfg = config.feature_config()
    features: list[np.ndarray] = []
    labels: list[str] = []
    groups: list[str] = []
    onsets: list[float] = []
    norm_groups: list[str] = []
    norm_medians: list[np.ndarray] = []
    norm_scales: list[np.ndarray] = []
    records_meta: list[dict] = []
    sampling_rate_ref = 0.0
    rejection_totals = {reason: 0 for reason in ("flat_channel", "amplitude")}

    for rel_path, _declared_channels in compatible:
        recording = chbmit.load_recording(dataset, rel_path, verify=verify)
        missing = [name for name in channels_ref if name not in recording.channels]
        if missing:
            raise DatasetError(
                f"The channel list of {rel_path} lacks shared channels: "
                + ", ".join(missing)
                + "."
            )
        if sampling_rate_ref == 0.0:
            sampling_rate_ref = recording.sampling_rate
        elif not np.isclose(sampling_rate_ref, recording.sampling_rate):
            raise DatasetError(f"Sampling rates differ inside case {case}.")

        filtered = filter_signal(
            recording.data, recording.sampling_rate, config.filter_config()
        )
        channel_indices = [recording.channels.index(name) for name in channels_ref]
        aligned = (
            filtered
            if len(channel_indices) == len(recording.channels)
            and channel_indices == list(range(len(recording.channels)))
            else filtered[channel_indices]
        )
        power_cache = BandPowerCache(aligned, recording.sampling_rate)
        duration = filtered.shape[1] / recording.sampling_rate
        windows = chbmit.labelled_windows(
            duration, recording.seizures, config.window_config()
        )
        eligible = {round(float(window.start), 6): window.label for window in windows}
        samples = int(round(config.window_seconds * recording.sampling_rate))
        total = filtered.shape[1]
        counts = {label: 0 for label in LABELS}
        rejected = {reason: 0 for reason in ("flat_channel", "amplitude")}
        # Check the artifact rule on every candidate window, including guard
        # windows, so per-recording normalisation stats match inference on the
        # same recording. Only labelled (non-guard) clean windows are stored.
        rows: list[np.ndarray] = []
        row_onsets: list[float] = []
        for onset in np.arange(
            0.0,
            duration - config.window_seconds + 1e-9,
            config.stride_seconds,
        ):
            first = int(round(float(onset) * recording.sampling_rate))
            last = first + samples
            if last > total:
                break
            reason = window_artifact_reason(filtered[:, first:last], feature_cfg)
            if reason is not None:
                rejected[reason] += 1
                continue
            rows.append(
                window_features(
                    aligned,
                    recording.sampling_rate,
                    first,
                    samples,
                    feature_cfg,
                    cache=power_cache,
                )
            )
            row_onsets.append(round(float(onset), 6))
        if rows:
            stacked = np.stack(rows).astype(np.float32)
            median, scale = normalisation_stats(stacked)
            shape = (len(channels_ref), feature_cfg.features_per_channel)
            norm_groups.append(rel_path)
            norm_medians.append(median.reshape(shape))
            norm_scales.append(scale.reshape(shape))
            row_lookup = dict(zip(row_onsets, rows, strict=True))
        else:
            row_lookup = {}
        for onset in row_onsets:
            label = eligible.get(onset)
            if label is None:
                continue
            features.append(row_lookup[onset])
            labels.append(label)
            groups.append(rel_path)
            onsets.append(onset)
            counts[label] += 1
        for reason, value in rejected.items():
            rejection_totals[reason] += value

        records_meta.append(
            {
                "path": rel_path,
                "duration_seconds": round(recording.duration_seconds, 3),
                "seizures": [[item.start, item.end] for item in recording.seizures],
                "windows": counts,
                "rejected_windows": sum(rejected.values()),
                "rejection_reasons": rejected,
            }
        )
        if progress:
            progress(
                f"{rel_path}: {counts['seizure']} seizure, "
                f"{counts['background']} background windows, "
                f"{sum(rejected.values())} rejected"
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
        "feature_dim_per_channel": feature_cfg.features_per_channel,
        "scales_seconds": (
            [config.window_seconds, config.context_seconds]
            if feature_cfg.scales == 2
            else [config.window_seconds]
        ),
        "channels": channels_ref,
        "sampling_rate": sampling_rate_ref,
        "label_rule": (
            "window midpoint inside a seizure is seizure; within guard_seconds "
            "is skipped; elsewhere background"
        ),
        "artifact_rule": (
            "Every candidate window (including guard windows) is checked: a "
            "filtered 2 s window is rejected when any channel std is below "
            f"{config.artifact_flat_std_uv} uV (flat_channel) or any channel "
            f"peak-to-peak value is above {config.artifact_ptp_limit_uv} uV "
            "(amplitude)."
        ),
        "normalisation_rule": (
            "Per-recording median and robust scale (IQR / 1.349 with std and "
            "1.0 fallbacks) of log1p band powers over every clean candidate "
            "window of that record are stored in features.npz as norm_median "
            "and norm_scale (records x channels x features)."
        ),
        "epochs": len(labels),
        "labels": sorted(set(labels)),
        "label_counts": {label: labels.count(label) for label in LABELS},
        "rejected_windows": int(sum(rejection_totals.values())),
        "rejection_reasons": rejection_totals,
        "subjects": [case],
        "records": records_meta,
        "skipped_records": skipped_records,
        "split": split,
    }
    payload = {
        "X": feature_array,
        "y": label_array,
        "subjects": np.asarray([case] * len(labels)),
        "groups": np.asarray(groups),
        "onsets": np.asarray(onsets, dtype=np.float64),
        "channels": np.asarray(channels_ref),
        "bands": np.asarray(BAND_ORDER),
    }
    if norm_groups:
        payload["norm_groups"] = np.asarray(norm_groups)
        payload["norm_median"] = np.stack(norm_medians).astype(np.float64)
        payload["norm_scale"] = np.stack(norm_scales).astype(np.float64)
    np.savez_compressed(output / "features.npz", **payload)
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
