"""Tests for the CHB-MIT downloader, labels, loader, epoching and splits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from app.datasets import chbmit
from app.datasets.errors import ChecksumError, DatasetError

DATASET_DIR = Path(__file__).resolve().parents[1] / "data" / "chbmit"

FAKE_SUMMARY = """Data Sampling Rate: 256 Hz
Channels in EDF Files:
Channel 1: FP1-F7
Channel 2: F7-T7

File Name: chb01_03.edf
File Start Time: 13:43:04
File End Time: 14:43:04
Number of Seizures in File: 2
Seizure 1 Start Time: 100 seconds
Seizure 1 End Time: 140 seconds
Seizure 2 Start Time: 500 seconds
Seizure 2 End Time: 560 seconds

File Name: chb01_04.edf
File Start Time: 14:43:12
File End Time: 15:43:12
Number of Seizures in File: 0
"""


def _fake_source(root: Path) -> Path:
    records = ["chb01/chb01_03.edf", "chb01/chb01_04.edf"]
    seiz = ["chb01/chb01_03.edf"]
    files = {
        "RECORDS": "\n".join(records) + "\n",
        "RECORDS-WITH-SEIZURES": "\n".join(seiz) + "\n",
        "chb01/chb01-summary.txt": FAKE_SUMMARY,
        "chb01/chb01_03.edf": "fake chb01_03",
        "chb01/chb01_04.edf": "fake chb01_04",
    }
    lines = []
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        body = text.encode()
        path.write_bytes(body)
        lines.append(f"{hashlib.sha256(body).hexdigest()} {rel}")
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    return root


def test_patient_mapping_merges_chb01_and_chb21() -> None:
    assert chbmit.patient_of("chb01") == "chb01"
    assert chbmit.patient_of("chb21") == "chb01"
    assert chbmit.patient_of("chb17") == "chb17"
    with pytest.raises(DatasetError):
        chbmit.patient_of("chb25")


def test_record_paths_accept_a_plus_name_and_branch_letters() -> None:
    assert chbmit.validate_record_path("chb01/chb01_03.edf") == "chb01/chb01_03.edf"
    assert chbmit.validate_record_path("chb02/chb02_16+.edf") == "chb02/chb02_16+.edf"
    assert chbmit.validate_record_path("chb17/chb17a_03.edf") == "chb17/chb17a_03.edf"
    with pytest.raises(DatasetError):
        chbmit.validate_record_path("chb02/chb01_03.edf")
    with pytest.raises(DatasetError):
        chbmit.validate_record_path("chb99/chb99_01.edf")


def test_summary_parser_reads_multiple_seizures_and_zero_counts() -> None:
    parsed = chbmit.parse_summary(FAKE_SUMMARY, "chb01")

    assert set(parsed) == {"chb01_03.edf", "chb01_04.edf"}
    first = parsed["chb01_03.edf"]
    assert first.start_time == "13:43:04" and first.end_time == "14:43:04"
    assert first.seizures == (
        chbmit.Seizure(100.0, 140.0),
        chbmit.Seizure(500.0, 560.0),
    )
    assert parsed["chb01_04.edf"].seizures == ()


@pytest.mark.parametrize(
    "summary",
    [
        # count says 1 but no times are listed
        "File Name: chb01_01.edf\nNumber of Seizures in File: 1\n",
        # end before start
        (
            "File Name: chb01_01.edf\nNumber of Seizures in File: 1\n"
            "Seizure Start Time: 30 seconds\nSeizure End Time: 20 seconds\n"
        ),
        # start without end
        (
            "File Name: chb01_01.edf\nNumber of Seizures in File: 1\n"
            "Seizure Start Time: 30 seconds\n"
        ),
        # end without start
        (
            "File Name: chb01_01.edf\nNumber of Seizures in File: 1\n"
            "Seizure End Time: 30 seconds\n"
        ),
        # no file entries at all
        "Data Sampling Rate: 256 Hz\n",
    ],
)
def test_summary_parser_rejects_inconsistent_text(summary: str) -> None:
    with pytest.raises(DatasetError):
        chbmit.parse_summary(summary, "chb01")


def test_downloader_verifies_index_summary_and_record(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source")
    target = tmp_path / "target"

    manifest = chbmit.download_records(
        target,
        records=["chb01/chb01_03.edf"],
        base_url=source.as_uri(),
        progress=None,
    )

    kinds = {entry["path"]: entry["kind"] for entry in manifest["files"]}
    assert kinds == {
        "RECORDS": "index",
        "RECORDS-WITH-SEIZURES": "index",
        "chb01/chb01-summary.txt": "summary",
        "chb01/chb01_03.edf": "record",
    }
    record = next(item for item in manifest["files"] if item["kind"] == "record")
    assert record["case"] == "chb01"
    assert record["in_seizure_list"] is True
    assert (target / "chb01/chb01_03.edf").read_text() == "fake chb01_03"
    assert chbmit.verify_manifest(target) == {
        "checked": 4,
        "ok": 4,
        "failed": [],
        "missing": [],
    }
    assert json.loads((target / chbmit.MANIFEST_FILE).read_text()) == manifest


def test_downloader_rejects_bad_checksum_and_keeps_no_record(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source")
    (source / "chb01/chb01_03.edf").write_text("tampered")
    target = tmp_path / "target"

    with pytest.raises(ChecksumError):
        chbmit.download_records(
            target,
            records=["chb01/chb01_03.edf"],
            base_url=source.as_uri(),
            progress=None,
        )

    assert not (target / "chb01/chb01_03.edf").exists()
    assert list(target.rglob("*.part")) == []


def test_downloader_needs_a_case_or_record(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source")
    target = tmp_path / "target"
    with pytest.raises(DatasetError):
        chbmit.download_records(target, base_url=source.as_uri(), progress=None)
    with pytest.raises(DatasetError):
        chbmit.download_records(
            target, records=["chb01/chb01_99.edf"], base_url=source.as_uri(), progress=None
        )


def test_downloader_reuses_local_file_and_manifest_detects_changes(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source")
    target = tmp_path / "target"
    chbmit.download_records(
        target, records=["chb01/chb01_03.edf"], base_url=source.as_uri(), progress=None
    )

    messages: list[str] = []
    manifest = chbmit.download_records(
        target,
        records=["chb01/chb01_03.edf"],
        base_url=source.as_uri(),
        progress=messages.append,
    )
    assert manifest["file_count"] == 4
    assert any(message.startswith("verified chb01/chb01_03.edf") for message in messages)

    (target / "chb01/chb01_03.edf").write_text("changed")
    (target / "chb01/chb01-summary.txt").unlink()
    report = chbmit.verify_manifest(target)
    # Four entries: two index files and the summary are unchanged; the record changed.
    assert report["checked"] == 3
    assert report["ok"] == 2
    assert [item["path"] for item in report["failed"]] == ["chb01/chb01_03.edf"]
    assert report["missing"] == ["chb01/chb01-summary.txt"]


def test_eeg_channel_filter_drops_dummy_ecg_and_vns() -> None:
    indices, names = chbmit.select_eeg_channels(
        [
            "FP1-F7",
            "T8-P8",
            "-",
            "ECG ECG",
            "VNS",
            "FP1-F7.",
            "--0",
            ".-3",
        ]
    )
    assert indices == [0, 1, 5]
    assert names == ["FP1-F7", "T8-P8", "FP1-F7"]


def test_window_labels_follow_midpoint_and_guard() -> None:
    config = chbmit.EpochConfig(window_seconds=2.0, stride_seconds=1.0, guard_seconds=5.0)
    windows = chbmit.labelled_windows(100.0, [chbmit.Seizure(40.0, 50.0)], config)

    seizure = [w for w in windows if w.label == "seizure"]
    background = [w for w in windows if w.label == "background"]
    # Midpoints inside [40, 50): 40, 41, ..., 49.
    assert [w.start for w in seizure] == [float(s) for s in range(39, 49)]
    assert all(w.seizure_index == 0 and w.stop == w.start + 2.0 for w in seizure)
    # 99 windows exist (starts 0..98). Guard skips midpoints 35..39 and 50..55.
    assert len(windows) + 11 == 99
    assert len(background) == 78
    for window in background:
        midpoint = (window.start + window.stop) / 2.0
        assert midpoint < 35.0 or midpoint > 55.0


def test_epoch_config_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        chbmit.EpochConfig(window_seconds=0.0)
    with pytest.raises(ValueError):
        chbmit.EpochConfig(window_seconds=2.0, stride_seconds=3.0)
    with pytest.raises(ValueError):
        chbmit.EpochConfig(guard_seconds=-1.0)


def _fake_recording(seconds: float = 100.0, rate: float = 10.0) -> chbmit.Recording:
    samples = int(seconds * rate)
    data = np.arange(2 * samples, dtype=np.float32).reshape(2, samples)
    return chbmit.Recording(
        case="chb01",
        file="chb01_03.edf",
        path="chb01/chb01_03.edf",
        sampling_rate=rate,
        channels=["FP1-F7", "F7-T7"],
        data=data,
        seizures=(chbmit.Seizure(40.0, 50.0),),
    )


def test_build_epochs_slices_the_right_samples() -> None:
    recording = _fake_recording()
    config = chbmit.EpochConfig(window_seconds=2.0, stride_seconds=1.0, guard_seconds=5.0)

    seizure = chbmit.build_epochs(recording, config, labels=("seizure",))
    assert seizure.epochs.shape == (10, 2, 20)
    assert seizure.epochs.dtype == np.float32
    assert seizure.labels == ["seizure"] * 10
    assert seizure.starts[0] == 39.0
    assert seizure.seizure_indices == [0] * 10
    # Window at 39 s starts at sample 390.
    assert np.array_equal(seizure.epochs[0], recording.data[:, 390:410])

    background = chbmit.build_epochs(recording, config, labels=("background",))
    assert background.epochs.shape == (78, 2, 20)
    assert set(background.labels) == {"background"}
    assert set(background.seizure_indices) == {None}

    empty = chbmit.build_epochs(_fake_recording(seconds=1.0), config)
    assert empty.epochs.shape == (0, 2, 20)
    assert empty.labels == []


def test_build_epochs_rejects_unknown_label() -> None:
    with pytest.raises(ValueError):
        chbmit.build_epochs(_fake_recording(), labels=("ictal",))


def test_patient_split_keeps_chb01_and_chb21_together() -> None:
    split = chbmit.patient_split(chbmit.CASES)

    assert split["counts"] == {"train": 18, "validation": 2, "test": 3}
    assert sum(split["counts"].values()) == 23
    all_cases = split["cases"]["train"] + split["cases"]["validation"] + split["cases"]["test"]
    assert sorted(all_cases) == list(chbmit.CASES)
    containing = [
        partition
        for partition in ("train", "validation", "test")
        if "chb01" in split["cases"][partition]
    ]
    assert len(containing) == 1
    assert "chb21" in split["cases"][containing[0]]
    assert chbmit.patient_split(chbmit.CASES) == split
    for partition in ("train", "validation", "test"):
        patients = {chbmit.patient_of(case) for case in split["cases"][partition]}
        assert sorted(patients) == split[partition]


def test_patient_split_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        chbmit.patient_split([])
    with pytest.raises(DatasetError):
        chbmit.patient_split(["chb01", "chb30"])


def test_parse_case_list_accepts_documented_forms() -> None:
    assert chbmit.parse_case_list("chb01-chb03") == ["chb01", "chb02", "chb03"]
    assert chbmit.parse_case_list("1-3") == ["chb01", "chb02", "chb03"]
    assert chbmit.parse_case_list("1-3,chb05") == ["chb01", "chb02", "chb03", "chb05"]
    assert chbmit.parse_case_list("chb02") == ["chb02"]
    assert chbmit.parse_case_list(" chb03 , chb01-chb02 ") == ["chb01", "chb02", "chb03"]
    for bad in ("", "chb03-chb01", "chb01-chb25", "0-3", "abc"):
        with pytest.raises(DatasetError):
            chbmit.parse_case_list(bad)


def test_cli_case_list_reaches_the_downloader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_download(target, *, cases=(), records=(), force=False, **kwargs):
        captured["target"] = Path(target)
        captured["cases"] = list(cases)
        captured["records"] = list(records)
        return {"file_count": 0, "total_bytes": 0}

    monkeypatch.setattr(chbmit, "download_records", fake_download)

    code = chbmit.main(["--target", str(tmp_path), "--cases", "chb01-chb03"])

    assert code == 0
    assert captured["target"] == tmp_path
    assert captured["cases"] == ["chb01", "chb02", "chb03"]
    assert captured["records"] == []


# ---------------------------------------------------------------------------
# Real data. These tests skip when the verified download is absent.
# ---------------------------------------------------------------------------

REAL_RECORD = DATASET_DIR / "chb02" / "chb02_16.edf"


def _real_or_skip() -> Path:
    if not REAL_RECORD.is_file():
        pytest.skip(f"real CHB-MIT file not present: {REAL_RECORD}")
    return DATASET_DIR


def test_real_summary_lists_the_expected_chb02_seizures() -> None:
    folder = _real_or_skip()
    summary = chbmit.load_summary(folder, "chb02")

    assert summary["chb02_16.edf"].seizures == (chbmit.Seizure(130.0, 212.0),)
    assert summary["chb02_16+.edf"].seizures == (chbmit.Seizure(2972.0, 3053.0),)
    assert summary["chb02_01.edf"].seizures == ()


def test_real_summary_annotations_for_one_record() -> None:
    folder = _real_or_skip()
    items = chbmit.summary_annotations(folder, "chb02_16.edf")
    assert items == [
        {
            "onset": 130.0,
            "duration": 82.0,
            "end": 212.0,
            "description": "Seizure",
            "source": "chbmit-summary",
        }
    ]


def test_real_recording_loader_and_event_epochs() -> None:
    folder = _real_or_skip()
    recording = chbmit.load_recording(folder, "chb02/chb02_16.edf")

    assert recording.sampling_rate == 256.0
    assert len(recording.channels) == 23
    assert recording.data.dtype == np.float32
    assert np.isfinite(recording.data).all()
    # The summary gives 09:31:46 to 09:47:45, which is 959 seconds.
    assert recording.duration_seconds == pytest.approx(959.0, abs=2.0)
    assert recording.seizures == (chbmit.Seizure(130.0, 212.0),)
    assert recording.data.shape == (23, int(round(recording.duration_seconds * 256)))

    config = chbmit.EpochConfig(window_seconds=2.0, stride_seconds=1.0, guard_seconds=30.0)
    seizure = chbmit.build_epochs(recording, config, labels=("seizure",))
    # Midpoints from 130 to 211 fall inside [130, 212).
    assert seizure.epochs.shape == (82, 23, 512)
    assert set(seizure.labels) == {"seizure"}
    assert set(seizure.seizure_indices) == {0}
    assert seizure.starts[0] == 129.0 and seizure.starts[-1] == 210.0
    assert np.isfinite(seizure.epochs).all()

    background = chbmit.build_epochs(recording, config, labels=("background",))
    assert background.epochs.shape[0] > 0
    assert set(background.labels) == {"background"}
    for start in background.starts:
        midpoint = start + 1.0
        assert midpoint < 100.0 or midpoint > 242.0


def test_real_manifest_verifies() -> None:
    folder = _real_or_skip()
    report = chbmit.verify_manifest(folder)

    assert report["checked"] > 0
    assert report["ok"] == report["checked"]
    assert report["failed"] == []
    assert report["missing"] == []
