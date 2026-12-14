"""Tests for filtering, normalisation and window segmentation."""

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient

from tests.edf_factory import write_edf

API = "/api/v1/eeg"


def _upload(client: TestClient, tmp_path: Path) -> str:
    path = write_edf(tmp_path / "chb01_processing.edf")
    with path.open("rb") as handle:
        response = client.post(
            f"{API}/upload",
            files={"file": (path.name, handle, "application/octet-stream")},
            data={"dataset_source": "upload", "subject_ref": "sub-01"},
        )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_signal_window_returns_filtered_channels(client: TestClient, tmp_path: Path) -> None:
    recording_id = _upload(client, tmp_path)
    response = client.get(
        f"{API}/{recording_id}/signal",
        params={"duration_seconds": 2, "normalisation": "zscore"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["recording_id"] == recording_id
    assert body["unit"] == "µV"
    assert body["sampling_frequency"] == 256.0
    assert body["start_seconds"] == 0.0
    assert [c["name"] for c in body["channels"]] == ["Fp1-F7", "Fp2-F8", "C3-P3", "C4-P4"]
    assert body["config"] == {
        "low_cut": 0.5,
        "high_cut": 40.0,
        "notch_freq": None,
        "normalisation": "zscore",
    }
    assert body["sample_count"] == len(body["channels"][0]["data"])
    assert all(isinstance(value, float) for value in body["channels"][0]["data"])


def test_signal_window_can_select_channels_and_range(client: TestClient, tmp_path: Path) -> None:
    recording_id = _upload(client, tmp_path)
    body = client.get(
        f"{API}/{recording_id}/signal",
        params={"channels": "C3-P3,Fp1-F7", "start_seconds": 1, "duration_seconds": 2},
    ).json()

    assert [c["name"] for c in body["channels"]] == ["C3-P3", "Fp1-F7"]
    assert body["start_seconds"] == 1.0
    assert body["duration_seconds"] == 2.0


def test_signal_window_rejects_unknown_channel(client: TestClient, tmp_path: Path) -> None:
    recording_id = _upload(client, tmp_path)
    response = client.get(f"{API}/{recording_id}/signal", params={"channels": "Oz"})
    assert response.status_code == 422
    assert "Oz" in response.json()["detail"]


def test_high_cut_above_nyquist_is_rejected(client: TestClient, tmp_path: Path) -> None:
    recording_id = _upload(client, tmp_path)
    response = client.get(f"{API}/{recording_id}/signal", params={"high_cut": 200})
    assert response.status_code == 422
    assert "Nyquist" in response.json()["detail"]


def test_start_beyond_recording_is_rejected(client: TestClient, tmp_path: Path) -> None:
    recording_id = _upload(client, tmp_path)
    response = client.get(f"{API}/{recording_id}/signal", params={"start_seconds": 30})
    assert response.status_code == 422
    assert "beyond the recording" in response.json()["detail"]


def test_notch_filter_is_reported_in_config(client: TestClient, tmp_path: Path) -> None:
    recording_id = _upload(client, tmp_path)
    body = client.get(f"{API}/{recording_id}/signal", params={"notch_freq": 50}).json()
    assert body["config"]["notch_freq"] == 50.0


def test_segmentation_returns_windows_with_band_powers(client: TestClient, tmp_path: Path) -> None:
    recording_id = _upload(client, tmp_path)
    response = client.post(
        f"{API}/{recording_id}/segment",
        json={"window_seconds": 1.0, "overlap": 0.0, "high_cut": 30.0},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["window_count"] == 4
    assert body["returned_windows"] == 4
    assert body["channels"] == ["Fp1-F7", "Fp2-F8", "C3-P3", "C4-P4"]
    # 256 Hz gives a 128 Hz Nyquist frequency, so every fixed band fits.
    assert list(body["bands"]) == ["delta", "theta", "alpha", "beta", "gamma"]
    first = body["windows"][0]
    assert first["start_seconds"] == 0.0
    assert first["end_seconds"] == 1.0
    assert first["rms"] > 0
    assert set(first["band_power"]) == set(body["bands"])
    assert abs(sum(first["relative_power"].values()) - 1.0) < 1e-4
    assert body["windows"][3]["start_seconds"] == 3.0


def test_segmentation_rejects_window_longer_than_recording(
    client: TestClient, tmp_path: Path
) -> None:
    recording_id = _upload(client, tmp_path)
    response = client.post(
        f"{API}/{recording_id}/segment", json={"window_seconds": 30.0}
    )
    assert response.status_code == 422
    assert "longer than the recording" in response.json()["detail"]


def test_segmentation_stores_processing_summary(client: TestClient, tmp_path: Path) -> None:
    recording_id = _upload(client, tmp_path)
    client.post(f"{API}/{recording_id}/segment", json={"window_seconds": 2.0})

    detail = client.get(f"{API}/{recording_id}").json()
    assert detail["processing_status"] == "segmented"
    # The stored file is not touched by processing.
    stored = client.get(f"{API}/{recording_id}").json()["storage_location"]
    assert stored.endswith(".edf")


def test_processing_leaves_the_stored_file_unchanged(
    client: TestClient, tmp_path: Path, upload_root: Path
) -> None:
    """Viewing and segmentation must not write to the stored file."""
    recording_id = _upload(client, tmp_path)
    detail = client.get(f"{API}/{recording_id}").json()
    stored = upload_root / detail["storage_location"]

    def fingerprint() -> tuple[int, str, int]:
        stat = stored.stat()
        digest = hashlib.sha256(stored.read_bytes()).hexdigest()
        return (stat.st_size, digest, stat.st_mtime_ns)

    before = fingerprint()
    signal = client.get(
        f"{API}/{recording_id}/signal",
        params={"duration_seconds": 2, "normalisation": "zscore", "notch_freq": 50},
    )
    assert signal.status_code == 200, signal.text
    segment = client.post(
        f"{API}/{recording_id}/segment", json={"window_seconds": 1.0, "overlap": 0.5}
    )
    assert segment.status_code == 200, segment.text
    after = fingerprint()

    assert after == before, "processing changed the stored file"
    assert after[1] == detail["checksum_sha256"]
    assert client.get(f"{API}/{recording_id}").json()["checksum_sha256"] == before[1]


def test_missing_recording_for_processing_returns_404(client: TestClient) -> None:
    assert client.get(f"{API}/nope/signal").status_code == 404
    assert client.post(f"{API}/nope/segment", json={}).status_code == 404
