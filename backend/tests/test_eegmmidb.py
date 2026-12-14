"""Tests for the EEGMMIDB downloader, checksum proof and annotation reader."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from app.datasets import eegmmidb
from app.datasets.eegmmidb import Event

# Real recordings are not committed. Tests that need them skip when the folder
# is absent, and use the local verified copy when it exists.
DATASET_DIR = Path(__file__).resolve().parents[1] / "data" / "eegmmidb"


def _fake_source(root: Path, records: dict[int, bytes] | None = None) -> Path:
    records = records or {4: b"0fake-edf-body"}
    lines = []
    for run, content in records.items():
        path = root / "S001" / f"S001R{run:02d}.edf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        lines.append(f"{hashlib.sha256(content).hexdigest()}  S001/S001R{run:02d}.edf")
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    return root


@pytest.mark.parametrize(
    ("run", "family", "mode", "t1", "t2"),
    [
        (1, "baseline", "baseline", None, None),
        (2, "baseline", "baseline", None, None),
        (3, "fist", "actual", "left_fist", "right_fist"),
        (4, "fist", "imagined", "left_fist", "right_fist"),
        (5, "hand_foot", "actual", "both_fists", "both_feet"),
        (6, "hand_foot", "imagined", "both_fists", "both_feet"),
        (11, "fist", "actual", "left_fist", "right_fist"),
        (14, "hand_foot", "imagined", "both_fists", "both_feet"),
    ],
)
def test_run_tasks_and_label_mapping(
    run: int, family: str, mode: str, t1: str | None, t2: str | None
) -> None:
    task = eegmmidb.describe_run(run)
    assert (task.family, task.mode) == (family, mode)
    assert (task.t1_label, task.t2_label) == (t1, t2)


def test_invalid_run_and_subject_are_rejected() -> None:
    with pytest.raises(eegmmidb.DatasetError):
        eegmmidb.describe_run(0)
    with pytest.raises(eegmmidb.DatasetError):
        eegmmidb.describe_run(15)
    with pytest.raises(eegmmidb.DatasetError):
        eegmmidb.record_path(110, 4)


def test_record_path_matches_dataset_layout() -> None:
    assert eegmmidb.record_path(1, 4) == "S001/S001R04.edf"
    assert eegmmidb.record_path(109, 14) == "S109/S109R14.edf"


def test_labelled_events_map_by_run() -> None:
    events = [
        Event(0.0, 4.2, "T0"),
        Event(4.2, 4.1, "T1"),
        Event(8.3, 4.2, "T2"),
        Event(12.5, 2.0, "UNKNOWN"),
    ]

    assert [event.label for event in eegmmidb.labelled_events(events, 4)] == [
        "left_fist",
        "right_fist",
    ]
    assert [event.label for event in eegmmidb.labelled_events(events, 6)] == [
        "both_fists",
        "both_feet",
    ]
    with_rest = eegmmidb.labelled_events(events, 4, include_rest=True)
    assert [event.label for event in with_rest] == ["rest", "left_fist", "right_fist"]
    # Baseline runs have no task codes.
    assert eegmmidb.labelled_events(events, 1) == []


def test_parse_sha256sums_ignores_bad_lines() -> None:
    digest = "a" * 64
    text = (
        f"{digest}  S001/S001R04.edf\n"
        f"{digest.upper()} *S001/S001R06.edf\n"
        "not-a-checksum  S001/S001R08.edf\n"
        f"{digest}  ./S001/S001R10.edf\n"
        "\n"
    )
    checksums = eegmmidb.parse_sha256sums(text)
    assert checksums == {
        "S001/S001R04.edf": digest,
        "S001/S001R06.edf": digest,
        "S001/S001R10.edf": digest,
    }


def test_download_verifies_files_and_writes_manifest(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source", {4: b"0fake-edf-body"})
    target = tmp_path / "target"
    messages: list[str] = []

    manifest = eegmmidb.download_records(
        target,
        subjects=[1],
        runs=[4],
        base_url=source.as_uri(),
        progress=messages.append,
    )

    stored = target / "S001" / "S001R04.edf"
    assert stored.read_bytes() == b"0fake-edf-body"
    assert (target / "SHA256SUMS.txt").is_file()
    assert manifest["dataset"] == eegmmidb.DATASET_NAME
    assert manifest["version"] == "1.0.0"
    assert manifest["license"] == eegmmidb.LICENSE
    assert manifest["file_count"] == 1
    entry = manifest["files"][0]
    assert entry["path"] == "S001/S001R04.edf"
    assert entry["run"] == 4
    assert entry["subject"] == "S001"
    assert entry["task"] == {"family": "fist", "mode": "imagined"}
    assert entry["verified"] is True
    assert entry["sha256"] == hashlib.sha256(b"0fake-edf-body").hexdigest()
    assert any("saved" in message for message in messages)

    on_disk = json.loads((target / eegmmidb.MANIFEST_FILE).read_text())
    assert on_disk == manifest


def test_second_run_uses_the_verified_local_file(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source")
    target = tmp_path / "target"
    eegmmidb.download_records(
        target, subjects=[1], runs=[4], base_url=source.as_uri(), progress=None
    )
    shutil.rmtree(source)

    messages: list[str] = []
    # The checksum list is cached in the target folder, so no download is needed.
    manifest = eegmmidb.download_records(
        target, subjects=[1], runs=[4], base_url=source.as_uri(), progress=messages.append
    )

    assert manifest["file_count"] == 1
    assert any("verified" in message for message in messages)


def test_checksum_mismatch_keeps_no_file(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source")
    (source / "S001" / "S001R04.edf").write_bytes(b"tampered body")
    target = tmp_path / "target"

    with pytest.raises(eegmmidb.ChecksumError):
        eegmmidb.download_records(
            target, subjects=[1], runs=[4], base_url=source.as_uri(), progress=None
        )

    assert not (target / "S001" / "S001R04.edf").exists()
    assert list(target.rglob("*.part")) == []
    assert not (target / eegmmidb.MANIFEST_FILE).exists()


def test_verify_manifest_reports_changed_and_missing(tmp_path: Path) -> None:
    source = _fake_source(tmp_path / "source", {4: b"body-a", 6: b"body-b"})
    target = tmp_path / "target"
    eegmmidb.download_records(
        target, subjects=[1], runs=[4, 6], base_url=source.as_uri(), progress=None
    )

    (target / "S001" / "S001R04.edf").write_bytes(b"changed")
    (target / "S001" / "S001R06.edf").unlink()

    report = eegmmidb.verify_manifest(target)
    assert report["checked"] == 1
    assert report["ok"] == 0
    assert [item["path"] for item in report["failed"]] == ["S001/S001R04.edf"]
    assert report["missing"] == ["S001/S001R06.edf"]


def _real_record(run: int) -> Path:
    path = DATASET_DIR / f"S001/S001R{run:02d}.edf"
    if not path.is_file():
        pytest.skip(f"real EEGMMIDB file not present: {path}")
    return path


@pytest.mark.parametrize(
    ("run", "expected"),
    [(4, {"left_fist", "right_fist"}), (6, {"both_fists", "both_feet"})],
)
def test_real_annotations_map_by_run(run: int, expected: set[str]) -> None:
    events = eegmmidb.read_events(_real_record(run))

    assert {"T0", "T1", "T2"} <= {event.code for event in events}
    labelled = eegmmidb.labelled_events(events, run)
    assert {event.label for event in labelled} == expected
    # Each 2-minute task run holds 15 cues in this dataset.
    assert len(labelled) >= 10
    assert all(event.duration > 0 for event in labelled)
    onsets = [event.onset for event in labelled]
    assert onsets == sorted(onsets)


def test_real_file_matches_published_checksum() -> None:
    sums = DATASET_DIR / eegmmidb.SUM_FILE
    record = _real_record(4)
    if not sums.is_file():
        pytest.skip(f"checksum list not present: {sums}")

    checksums = eegmmidb.parse_sha256sums(sums.read_text(encoding="utf-8", errors="replace"))
    digest = checksums.get("S001/S001R04.edf")
    assert digest is not None
    assert eegmmidb.sha256_of(record) == (record.stat().st_size, digest)
