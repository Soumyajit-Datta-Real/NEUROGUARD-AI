"""Tests for the optional Nemotron analysis explanation."""

from __future__ import annotations

import json
from typing import Any, Self

import pytest

from app.api.v1 import analyses
from app.core.config import settings
from app.db.models import Analysis, CandidateEvent, Recording
from app.db.session import SessionLocal
from app.inference import nemotron


def test_health_does_not_require_unused_scikit_learn(client) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == "2.0.0"
    assert "sklearn" not in {component["name"] for component in body["components"]}


def _completed_analysis() -> str:
    with SessionLocal() as db:
        recording = Recording(
            original_filename="private-recording.edf",
            storage_location="not-sent-to-provider.edf",
            file_format="EDF",
            sampling_frequency=256.0,
            channel_count=4,
            duration_seconds=10.0,
            dataset_source="upload",
            subject_ref="private-subject",
            processing_status="analyzed",
        )
        db.add(recording)
        db.flush()
        analysis = Analysis(
            recording_id=recording.id,
            analysis_status="completed",
            processing_configuration=json.dumps(
                {
                    "model": {"architecture": "test-model", "version": "1"},
                    "scoring": {
                        "threshold": 0.5,
                        "windows_scored": 9,
                        "positive_windows": 2,
                        "max_smoothed_probability": 0.8,
                        "mean_smoothed_probability": 0.3,
                        "event_count": 1,
                        "duration_seconds": 10.0,
                        "events_per_hour": 360.0,
                        "quality": {"flagged_windows": 1, "warnings": ["quality flag"]},
                    },
                }
            ),
        )
        db.add(analysis)
        db.flush()
        db.add(
            CandidateEvent(
                analysis_id=analysis.id,
                start_time=2.0,
                end_time=6.0,
                predicted_class="seizure",
                model_score=0.8,
                uncertainty=0.72,
                relevant_channels=json.dumps(
                    [{"channel": "Fp1-F7", "contribution": 1.0, "share": 1.0}]
                ),
            )
        )
        db.commit()
        return analysis.id


def test_nemotron_summary_requires_explicit_external_consent(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis_id = _completed_analysis()
    monkeypatch.setattr(settings, "nvidia_api_key", None)

    response = client.post(
        f"/api/v1/analyses/{analysis_id}/nemotron-summary",
        json={"share_derived_results": False},
    )

    assert response.status_code == 400
    assert "Confirm external processing" in response.json()["detail"]


def test_nemotron_summary_requires_completed_analysis(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis_id = _completed_analysis()
    with SessionLocal() as db:
        analysis = db.get(Analysis, analysis_id)
        assert analysis is not None
        analysis.analysis_status = "running"
        db.commit()
    monkeypatch.setattr(settings, "nvidia_api_key", "test-token")

    response = client.post(
        f"/api/v1/analyses/{analysis_id}/nemotron-summary",
        json={"share_derived_results": True},
    )

    assert response.status_code == 409
    assert "after an analysis completes" in response.json()["detail"]


def test_nemotron_summary_returns_clear_setup_error_without_key(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis_id = _completed_analysis()
    monkeypatch.setattr(settings, "nvidia_api_key", None)

    response = client.post(
        f"/api/v1/analyses/{analysis_id}/nemotron-summary",
        json={"share_derived_results": True},
    )

    assert response.status_code == 503
    assert "NEUROGUARD_NVIDIA_API_KEY" in response.json()["detail"]


def test_nemotron_summary_sends_only_structured_results_and_persists(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis_id = _completed_analysis()
    sent: dict[str, Any] = {}

    def fake_summary(context: dict[str, Any]) -> dict[str, str]:
        sent.update(context)
        return {
            "summary": "Summary\nCandidate output is uncertain.",
            "model": "nvidia/llama-3.1-nemotron-ultra-253b-v1",
        }

    monkeypatch.setattr(analyses.nemotron, "summarize_results", fake_summary)
    monkeypatch.setattr(settings, "nvidia_api_key", "test-token")

    response = client.post(
        f"/api/v1/analyses/{analysis_id}/nemotron-summary",
        json={"share_derived_results": True},
    )

    assert response.status_code == 200, response.text
    assert response.json()["summary"] == "Summary\nCandidate output is uncertain."
    assert response.json()["model"] == "nvidia/llama-3.1-nemotron-ultra-253b-v1"
    assert sent["candidate_events"][0]["relevant_channels"] == ["Fp1-F7"]
    assert "private-recording.edf" not in json.dumps(sent)
    assert "private-subject" not in json.dumps(sent)
    assert analysis_id not in json.dumps(sent)

    detail = client.get(f"/api/v1/analyses/{analysis_id}").json()
    assert detail["nemotron_summary"] == response.json()["summary"]
    assert detail["nemotron_model"] == response.json()["model"]
    assert detail["nemotron_generated_at"] is not None


def test_provider_uses_nvidia_chat_completions_without_putting_key_in_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeResponse:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"choices":[{"message":{"content":"Summary\\nNo diagnosis."}}]}'

    captured: dict[str, Any] = {}

    def fake_urlopen(request, timeout: float):
        captured["url"] = request.full_url
        captured["authorization"] = request.get_header("Authorization")
        captured["timeout"] = timeout
        captured["body"] = json.loads(request.data)
        return FakeResponse()

    monkeypatch.setattr(settings, "nvidia_api_key", "private-test-token")
    monkeypatch.setattr(nemotron, "urlopen", fake_urlopen)

    result = nemotron.summarize_results(
        {"scoring": {"event_count": 1}, "candidate_events": []}
    )

    assert result["summary"] == "Summary\nNo diagnosis."
    assert captured["url"] == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert captured["authorization"] == "Bearer private-test-token"
    assert captured["body"]["model"] == "nvidia/llama-3.1-nemotron-ultra-253b-v1"
    assert "private-test-token" not in json.dumps(captured["body"])
    system_message = captured["body"]["messages"][0]["content"]
    assert "Do not diagnose" in system_message
