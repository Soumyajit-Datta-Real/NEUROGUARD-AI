"""Run one queued analysis job and save its candidate events."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Callable

from sqlalchemy import select

from app.core.config import settings
from app.core.logging import get_logger
from app.db.models import Analysis, AuditLog, CandidateEvent, Recording, WindowScore
from app.db.session import session_scope
from app.eeg import service
from app.inference import predictor

log = get_logger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def process_analysis(
    analysis_id: str, progress: Callable[[str], None] | None = None
) -> str:
    """Run one analysis job and return its final status."""
    try:
        with session_scope() as db:
            analysis = db.get(Analysis, analysis_id)
            if analysis is None:
                log.warning("Analysis %s no longer exists", analysis_id)
                return "missing"
            if analysis.analysis_status not in {"queued", "running"}:
                return analysis.analysis_status

            analysis.analysis_status = "running"
            analysis.started_at = _utcnow()
            analysis.error_message = None
            db.commit()

            recording = db.get(Recording, analysis.recording_id)
            if recording is None:
                raise predictor.InferenceError("The recording no longer exists.")
            try:
                metadata = json.loads(analysis.processing_configuration or "{}")
            except json.JSONDecodeError as exc:
                raise predictor.InferenceError("The analysis settings are not readable.") from exc
            entry = metadata.get("model")
            if not isinstance(entry, dict):
                raise predictor.InferenceError("The analysis has no saved model settings.")

            result = predictor.predict_recording(
                service.signal_path(recording),
                entry,
                model_root=settings.resolve(settings.model_dir),
                progress=progress,
            )

            for old in db.scalars(
                select(CandidateEvent).where(CandidateEvent.analysis_id == analysis.id)
            ).all():
                db.delete(old)
            for old in db.scalars(
                select(WindowScore).where(WindowScore.analysis_id == analysis.id)
            ).all():
                db.delete(old)
            for event in result["events"]:
                db.add(
                    CandidateEvent(
                        analysis_id=analysis.id,
                        start_time=event["start_time"],
                        end_time=event["end_time"],
                        predicted_class=event["predicted_class"],
                        model_score=event["model_score"],
                        uncertainty=event["uncertainty"],
                        relevant_channels=(
                            json.dumps(event["relevant_channels"])
                            if event["relevant_channels"] is not None
                            else None
                        ),
                    )
                )
            for window in result.get("windows", []):
                db.add(
                    WindowScore(
                        analysis_id=analysis.id,
                        onset=window["onset"],
                        end=window["end"],
                        probability=window["probability"],
                        smoothed_probability=window["smoothed_probability"],
                        positive=bool(window["positive"]),
                    )
                )
            metadata["scoring"] = result["summary"]
            metadata["channels_used"] = result["channels_used"]
            metadata["window_scores"] = len(result.get("windows", []))
            analysis.processing_configuration = json.dumps(metadata)
            analysis.analysis_status = "completed"
            analysis.completed_at = _utcnow()
            recording.processing_status = "analyzed"
            db.add(
                AuditLog(
                    action="analysis.completed",
                    resource_id=analysis.id,
                    detail=f"{len(result['events'])} candidate events",
                )
            )
            db.commit()
            return "completed"
    except Exception as exc:
        log.exception("Analysis %s failed", analysis_id)
        if isinstance(exc, predictor.InferenceError):
            message = str(exc)
        else:
            message = f"Inference failed: {exc}"
        with session_scope() as db:
            analysis = db.get(Analysis, analysis_id)
            if analysis is not None:
                analysis.analysis_status = "failed"
                analysis.error_message = message
                analysis.completed_at = _utcnow()
                db.add(
                    AuditLog(
                        action="analysis.failed",
                        resource_id=analysis.id,
                        detail=message,
                    )
                )
                db.commit()
        return "failed"


def recover_pending(submit: Callable[[str], None]) -> list[str]:
    """Fail jobs left running by a restart and requeue jobs still queued."""
    queued: list[str] = []
    with session_scope() as db:
        rows = db.scalars(
            select(Analysis).where(Analysis.analysis_status.in_(["queued", "running"]))
        ).all()
        for row in rows:
            if row.analysis_status == "running":
                row.analysis_status = "failed"
                row.error_message = "Interrupted by a server restart."
                row.completed_at = _utcnow()
                db.add(
                    AuditLog(
                        action="analysis.failed",
                        resource_id=row.id,
                        detail=row.error_message,
                    )
                )
            else:
                queued.append(row.id)
    for analysis_id in queued:
        submit(analysis_id)
    return queued
