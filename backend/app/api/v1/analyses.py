"""Analysis endpoints: queue inference jobs and read their results."""

from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import func, select

from app.api.deps import DbSession
from app.core.logging import get_logger
from app.db.models import Analysis, AuditLog, CandidateEvent, Recording, WindowScore
from app.eeg import annotations as annotation_reader
from app.eeg import service
from app.inference import predictor, registry
from app.jobs.queue import job_queue
from app.reports import service as report_service
from app.schemas.analyses import (
    AnalysisCreateRequest,
    AnalysisDetail,
    AnalysisListResponse,
    AnalysisSummary,
    AnnotationComparisonResponse,
    CandidateEventResponse,
    WindowComparisonResponse,
)
from app.schemas.eeg import AnnotationItem
from app.schemas.reports import ReportSummary

router = APIRouter()
log = get_logger(__name__)

SNAPSHOT_KEYS = (
    "model_name",
    "version",
    "architecture",
    "checkpoint_location",
    "training_dataset",
    "labels",
    "channels",
    "threshold",
    "event_config",
    "feature_spec",
)


def _metadata(analysis: Analysis) -> dict[str, Any]:
    try:
        payload = json.loads(analysis.processing_configuration or "{}")
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _summary(
    analysis: Analysis, filename: str | None, event_count: int
) -> AnalysisSummary:
    metadata = _metadata(analysis)
    model = metadata.get("model") if isinstance(metadata.get("model"), dict) else {}
    scoring = metadata.get("scoring")
    return AnalysisSummary(
        id=analysis.id,
        recording_id=analysis.recording_id,
        recording_filename=filename,
        model_id=analysis.model_id,
        model_name=model.get("model_name"),
        model_version=model.get("version"),
        status=analysis.analysis_status,
        error_message=analysis.error_message,
        started_at=analysis.started_at,
        completed_at=analysis.completed_at,
        event_count=event_count,
        scoring=scoring if isinstance(scoring, dict) else None,
    )


def _channel_contributions(text: str | None) -> list[dict[str, Any]] | None:
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, list):
        return None
    return [item for item in payload if isinstance(item, dict)]


def _event_response(event: CandidateEvent) -> CandidateEventResponse:
    return CandidateEventResponse(
        id=event.id,
        start_time=event.start_time,
        end_time=event.end_time,
        predicted_class=event.predicted_class,
        model_score=event.model_score,
        uncertainty=event.uncertainty,
        relevant_channels=_channel_contributions(event.relevant_channels),
    )


@router.post(
    "",
    response_model=AnalysisDetail,
    status_code=status.HTTP_201_CREATED,
    summary="Queue an analysis for a stored EDF recording",
)
def create_analysis(payload: AnalysisCreateRequest, db: DbSession) -> AnalysisDetail:
    recording = service.get_recording(db, payload.recording_id)
    if recording is None:
        raise HTTPException(status_code=404, detail="Recording not found.")

    try:
        if payload.model_name:
            entry = registry.get_entry(payload.model_name)
            if entry is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Model '{payload.model_name}' is not registered.",
                )
        else:
            entry = registry.active_entry()
            if entry is None:
                raise HTTPException(
                    status_code=409,
                    detail="No active model. Register a model and activate it first.",
                )
        channel_names = [channel.name for channel in service.channels_of(recording)]
        predictor.check_supported(
            recording.file_format,
            recording.sampling_frequency,
            channel_names,
            entry,
        )
    except predictor.InferenceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except registry.RegistryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.reason) from exc

    model_row = registry.model_row_for(db, entry)
    snapshot = {key: entry.get(key) for key in SNAPSHOT_KEYS}
    analysis = Analysis(
        recording_id=recording.id,
        model_id=model_row.id,
        processing_configuration=json.dumps({"model": snapshot}),
        analysis_status="queued",
    )
    db.add(analysis)
    db.flush()
    db.add(
        AuditLog(
            action="analysis.create",
            resource_id=analysis.id,
            detail=(
                f"recording {recording.id} with model {entry['model_name']} "
                f"v{entry['version']}"
            ),
        )
    )
    db.commit()
    db.refresh(analysis)

    summary = _summary(analysis, recording.original_filename, 0)
    job_queue.submit(analysis.id)
    log.info(
        "Queued analysis %s for recording %s with model %s",
        analysis.id,
        recording.id,
        entry["model_name"],
    )
    return AnalysisDetail(**summary.model_dump(), events=[])


@router.get(
    "",
    response_model=AnalysisListResponse,
    summary="List analyses",
)
def list_analyses(
    db: DbSession,
    recording_id: str | None = Query(None, description="Only analyses of this recording"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> AnalysisListResponse:
    statement = (
        select(Analysis, Recording.original_filename)
        .join(Recording, Analysis.recording_id == Recording.id)
        .order_by(
            Analysis.started_at.is_(None).desc(),
            Analysis.started_at.desc(),
            Analysis.id.desc(),
        )
        .limit(limit)
        .offset(offset)
    )
    count_statement = select(func.count()).select_from(Analysis)
    if recording_id:
        statement = statement.where(Analysis.recording_id == recording_id)
        count_statement = count_statement.where(Analysis.recording_id == recording_id)

    rows = db.execute(statement).all()
    total = int(db.scalar(count_statement) or 0)
    ids = [analysis.id for analysis, _ in rows]
    counts: dict[str, int] = {}
    if ids:
        for analysis_id, count in db.execute(
            select(CandidateEvent.analysis_id, func.count())
            .where(CandidateEvent.analysis_id.in_(ids))
            .group_by(CandidateEvent.analysis_id)
        ).all():
            counts[analysis_id] = int(count)
    return AnalysisListResponse(
        analyses=[
            _summary(analysis, filename, counts.get(analysis.id, 0))
            for analysis, filename in rows
        ],
        total=total,
    )


@router.get(
    "/{analysis_id}",
    response_model=AnalysisDetail,
    summary="Analysis status, metrics and candidate events",
)
def get_analysis(analysis_id: str, db: DbSession) -> AnalysisDetail:
    row = db.execute(
        select(Analysis, Recording.original_filename)
        .join(Recording, Analysis.recording_id == Recording.id)
        .where(Analysis.id == analysis_id)
    ).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    analysis, filename = row
    events = db.scalars(
        select(CandidateEvent)
        .where(CandidateEvent.analysis_id == analysis.id)
        .order_by(CandidateEvent.start_time, CandidateEvent.id)
    ).all()
    summary = _summary(analysis, filename, len(events))
    return AnalysisDetail(
        **summary.model_dump(),
        events=[_event_response(event) for event in events],
    )


@router.get(
    "/{analysis_id}/comparison",
    response_model=AnnotationComparisonResponse,
    summary="Compare candidate events and windows with expert annotations",
)
def compare_analysis(
    analysis_id: str,
    db: DbSession,
    min_overlap_seconds: float = Query(0.0, ge=0.0, le=3600.0),
    min_annotation_coverage: float = Query(0.0, ge=0.0, le=1.0),
    min_event_coverage: float = Query(0.0, ge=0.0, le=1.0),
    match_mode: Literal["any", "one_to_one"] = Query("any"),
    window_overlap_fraction: float = Query(0.5, ge=0.0, le=1.0),
) -> AnnotationComparisonResponse:
    row = db.execute(
        select(Analysis, Recording)
        .join(Recording, Analysis.recording_id == Recording.id)
        .where(Analysis.id == analysis_id)
    ).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    analysis, recording = row
    annotation_rows = service.annotations_of(db, recording.id)
    annotations = [
        {
            "id": item.id,
            "onset": item.onset,
            "duration": item.duration,
            "end": item.end,
            "description": item.description,
            "source": item.source,
        }
        for item in annotation_rows
    ]
    events = db.scalars(
        select(CandidateEvent)
        .where(CandidateEvent.analysis_id == analysis.id)
        .order_by(CandidateEvent.start_time, CandidateEvent.id)
    ).all()
    event_dicts = [
        {
            "id": event.id,
            "start_time": event.start_time,
            "end_time": event.end_time,
            "predicted_class": event.predicted_class,
            "model_score": event.model_score,
            "uncertainty": event.uncertainty,
            "relevant_channels": _channel_contributions(event.relevant_channels),
        }
        for event in events
    ]
    result = annotation_reader.compare_intervals(
        event_dicts,
        annotations,
        min_overlap_seconds=min_overlap_seconds,
        min_annotation_coverage=min_annotation_coverage,
        min_event_coverage=min_event_coverage,
        match_mode=match_mode,
    )

    window_rows = db.scalars(
        select(WindowScore)
        .where(WindowScore.analysis_id == analysis.id)
        .order_by(WindowScore.onset, WindowScore.id)
    ).all()
    metadata = _metadata(analysis)
    scoring = metadata.get("scoring")
    threshold = (
        scoring.get("threshold")
        if isinstance(scoring, dict) and scoring.get("threshold") is not None
        else None
    )
    if not annotation_rows:
        window_result = annotation_reader.unavailable_window_comparison(
            window_overlap_fraction=window_overlap_fraction,
            threshold=threshold,
            total_windows=len(window_rows),
            note=(
                "No expert annotation is stored for this recording. Import "
                "annotations from the EDF+ file or a CHB-MIT summary first."
            ),
        )
    elif not window_rows:
        window_result = annotation_reader.unavailable_window_comparison(
            window_overlap_fraction=window_overlap_fraction,
            threshold=threshold,
            total_windows=0,
            note=(
                "This analysis has no stored window scores. Run the analysis "
                "again to compare windows."
            ),
        )
    elif threshold is None:
        window_result = annotation_reader.unavailable_window_comparison(
            window_overlap_fraction=window_overlap_fraction,
            threshold=None,
            total_windows=len(window_rows),
            note="The analysis has no saved threshold, so windows cannot be labelled.",
        )
    else:
        window_dicts = [
            {
                "onset": item.onset,
                "end": item.end,
                "probability": item.probability,
                "smoothed_probability": item.smoothed_probability,
                "positive": item.positive,
            }
            for item in window_rows
        ]
        window_result = annotation_reader.compare_windows(
            window_dicts,
            annotations,
            threshold=float(threshold),
            window_overlap_fraction=window_overlap_fraction,
        )

    extra_events = [CandidateEventResponse(**item) for item in result["extra_events"]]
    return AnnotationComparisonResponse(
        analysis_id=analysis.id,
        recording_id=recording.id,
        annotations_available=bool(annotation_rows),
        annotations=[AnnotationItem(**item) for item in annotations],
        events=[_event_response(event) for event in events],
        rule=result["rule"],
        match_mode=result["match_mode"],
        min_overlap_seconds=result["min_overlap_seconds"],
        min_annotation_coverage=result["min_annotation_coverage"],
        min_event_coverage=result["min_event_coverage"],
        matches=result["matches"],
        missed_annotations=[
            AnnotationItem(**item) for item in result["missed_annotations"]
        ],
        extra_events=extra_events,
        summary=result["summary"],
        window_comparison=WindowComparisonResponse(**window_result),
    )


@router.post(
    "/{analysis_id}/report",
    response_model=ReportSummary,
    status_code=status.HTTP_201_CREATED,
    summary="Generate a PDF report for a completed analysis",
)
def create_analysis_report(analysis_id: str, db: DbSession) -> ReportSummary:
    try:
        summary = report_service.create_report(db, analysis_id)
    except report_service.ReportError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    return ReportSummary(**summary)
