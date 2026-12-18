"""End-to-end tests for EEG upload, metadata and deletion."""

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient

from tests.edf_factory import write_edf

API = "/api/v1/eeg"


def _edf(tmp_path: Path, name: str = "chb01_test.edf") -> Path:
    return write_edf(tmp_path / name)


def _upload(client: TestClient, path: Path, **form: str):
    with path.open("rb") as handle:
        return client.post(
            f"{API}/upload",
            files={"file": (path.name, handle, "application/octet-stream")},
            data=form,
        )


def test_upload_edf_returns_real_metadata(client: TestClient, tmp_path: Path) -> None:
    path = _edf(tmp_path)
    response = _upload(client, path, dataset_source="upload", subject_ref="sub-01")

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["file_format"] in {"EDF", "EDF+"}
    assert body["channel_count"] == 4
    assert body["sampling_frequency"] == 256.0
    assert body["duration_seconds"] == 4.0
    assert body["processing_status"] == "ready"
    assert body["subject_ref"] == "sub-01"
    assert body["checksum_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert body["size_bytes"] == path.stat().st_size


def test_uploaded_file_is_stored_under_recording_id(
    client: TestClient, tmp_path: Path, upload_root: Path
) -> None:
    body = _upload(client, _edf(tmp_path)).json()
    stored = upload_root / body["storage_location"]
    assert stored.is_file()
    assert body["id"] in body["storage_location"]
    assert body["checksum_sha256"] == hashlib.sha256(stored.read_bytes()).hexdigest()


def test_channels_endpoint_lists_signal_channels(
    client: TestClient, tmp_path: Path
) -> None:
    body = _upload(client, _edf(tmp_path)).json()
    channels = client.get(f"{API}/{body['id']}/channels")

    assert channels.status_code == 200
    payload = channels.json()
    assert payload["channel_count"] == 4
    names = [c["name"] for c in payload["channels"]]
    assert names == ["Fp1-F7", "Fp2-F8", "C3-P3", "C4-P4"]
    assert payload["channels"][0]["kind"] == "eeg"
    assert payload["channels"][0]["sampling_frequency"] == 256.0


def test_list_and_delete_recording(
    client: TestClient, tmp_path: Path, upload_root: Path
) -> None:
    body = _upload(client, _edf(tmp_path)).json()
    listed = client.get(API).json()
    assert listed["total"] == 1
    assert listed["recordings"][0]["id"] == body["id"]

    removed = client.delete(f"{API}/{body['id']}")
    assert removed.status_code == 200
    assert removed.json() == {"deleted": True, "recording_id": body["id"]}
    assert client.get(f"{API}/{body['id']}").status_code == 404
    assert not (upload_root / body["id"]).exists()
    assert client.get(API).json()["total"] == 0


def test_missing_recording_returns_404(client: TestClient) -> None:
    assert client.get(f"{API}/does-not-exist").status_code == 404
    assert client.get(f"{API}/does-not-exist/channels").status_code == 404
    assert client.delete(f"{API}/does-not-exist").status_code == 404


def test_unsupported_extension_is_rejected(client: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("not eeg")
    response = _upload(client, path)
    assert response.status_code == 415
    assert ".txt" in response.json()["detail"]


def test_malformed_edf_is_rejected_and_cleaned_up(
    client: TestClient, tmp_path: Path, upload_root: Path
) -> None:
    path = tmp_path / "broken.edf"
    path.write_bytes(b"0" + b"\x00" * 300)
    response = _upload(client, path)

    assert response.status_code == 422
    assert "EDF" in response.json()["detail"]
    assert list(upload_root.iterdir()) == []
    assert client.get(API).json()["total"] == 0


def test_size_limit_is_enforced(client: TestClient, tmp_path: Path, upload_root: Path) -> None:
    path = tmp_path / "big.edf"
    path.write_bytes(b"0" + b"\x00" * (1024 * 1024 + 10))
    response = _upload(client, path)

    assert response.status_code == 413
    assert "limit" in response.json()["detail"].lower()
    assert list(upload_root.iterdir()) == []


def test_client_filename_cannot_escape_upload_folder(
    client: TestClient, tmp_path: Path
) -> None:
    path = _edf(tmp_path)
    with path.open("rb") as handle:
        response = client.post(
            f"{API}/upload",
            files={"file": ("../../etc/evil recording.edf", handle, "application/octet-stream")},
        )
    assert response.status_code == 201
    body = response.json()
    assert "/" not in body["original_filename"]
    assert body["original_filename"] == "evil_recording.edf"


def test_invalid_dataset_source_is_rejected(client: TestClient, tmp_path: Path) -> None:
    response = _upload(client, _edf(tmp_path), dataset_source="made-up")
    assert response.status_code == 422
    assert "dataset_source" in response.json()["detail"]


def test_csv_requires_sampling_rate(client: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "rec.csv"
    path.write_text("time,Fp1,Fp2\n0,1,2\n0.01,3,4\n")
    response = _upload(client, path)
    assert response.status_code == 422
    assert "sampling_rate" in response.json()["detail"]


def test_csv_with_sampling_rate_is_accepted(client: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "rec.csv"
    rows = "\n".join(f"{i / 100:.2f},{i % 7},{i % 5}" for i in range(200))
    path.write_text(f"time,Fp1,Fp2\n{rows}\n")

    response = _upload(client, path, sampling_rate="100")
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["file_format"] == "CSV"
    assert body["channel_count"] == 2
    assert body["sampling_frequency"] == 100.0
    assert body["duration_seconds"] == 2.0

    channels = client.get(f"{API}/{body['id']}/channels").json()
    assert [c["name"] for c in channels["channels"]] == ["Fp1", "Fp2"]


def test_empty_file_is_rejected(client: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "empty.edf"
    path.write_bytes(b"")
    assert _upload(client, path).status_code == 422
