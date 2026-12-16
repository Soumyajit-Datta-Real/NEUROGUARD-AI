"""EEG recording endpoints."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status

from app.api.deps import DbSession
from app.core.config import settings
from app.core.logging import get_logger
from app.datasets import chbmit
from app.datasets.errors import DatasetError
from app.db.models import Recording
from app.eeg import annotations as annotation_reader
from app.eeg import service
from app.eeg.loader import EegReadError, read_header
from app.eeg.service import summarize
from app.eeg.storage import UploadRejected, delete_stored, store_upload
from app.inference import predictor, registry
from app.processing import engine as processing
from app.processing.config import ProcessingConfig, ProcessingError
from app.schemas.eeg import (
    AnnotationCreateRequest,
    AnnotationItem,
    AnnotationsResponse,
    ChannelsResponse,
    DeleteResponse,
    InferenceCompatibilityResponse,
    RecordingDetail,
    RecordingListResponse,
)
from app.schemas.processing import SegmentRequest, SegmentResponse, SignalWindowResponse

router = APIRouter()
log = get_logger(__name__)

MAX_UPLOAD_BYTES = settings.max_upload_mb * 1024 * 1024
DATASET_SOURCES = {"upload", "eegmmidb", "eegmat", "chb-mit", "tusz", "other"}


def _upload_root() -> Path:
    root = settings.resolve(settings.upload_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _processing_target(db: DbSession, recording_id: str) -> tuple[Recording, Path]:
    """Find the recording and its stored file. Never writes to the file."""
    recording = service.get_recording(db, recording_id)
    if recording is None:
        raise HTTPException(status_code=404, detail="Recording not found.")
    if not recording.sampling_frequency:
        raise HTTPException(
            status_code=422,
            detail="This recording has no sampling frequency, so it cannot be processed.",
        )
    path = service.signal_path(recording)
    if not path.is_file():
        raise HTTPException(
            status_code=422, detail="The stored signal file is missing from disk."
        )
    return recording, path


def _split_channels(channels: str | None) -> list[str] | None:
    if not channels:
        return None
    names = [name.strip() for name in channels.split(",") if name.strip()]
    return names or None


def _annotations_response(
    recording: Recording,
    rows: list,
    *,
    import_label: str | None = None,
) -> AnnotationsResponse:
    count = len(rows)
    if count > 0:
        note = (
            f"{count} annotation(s) imported from the {import_label}."
            if import_label
            else f"{count} annotation(s) stored in the database."
        )
    elif import_label:
        note = f"The {import_label} contained no annotation. Nothing was imported."
    elif str(recording.file_format).upper().startswith("EDF"):
        note = (
            "No annotation is stored for this recording. Import annotations "
            "from the EDF+ file or a CHB-MIT summary."
        )
    else:
        note = (
            "CSV files have no annotation channel, so no expert annotation is "
            "available."
        )
    return AnnotationsResponse(
        recording_id=recording.id,
        file_format=recording.file_format,
        annotation_count=count,
        annotations=[
            AnnotationItem(
                id=row.id,
                onset=row.onset,
                duration=row.duration,
                end=row.end,
                description=row.description,
                source=row.source,
            )
            for row in rows
        ],
        note=note,
    )


def _chbmit_summary_items(recording: Recording) -> list[dict]:
    case = (recording.subject_ref or "").strip().lower()
    if not re.fullmatch(r"chb\d{2}", case):
        case = None
    dataset_dir = settings.resolve(settings.data_dir) / "chbmit"
    return chbmit.summary_annotations(
        dataset_dir, recording.original_filename, case=case
    )


@router.post(
    "/upload",
    response_model=RecordingDetail,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and validate an EEG recording",
)
async def upload_recording(
    db: DbSession,
    file: UploadFile = File(..., description="EDF, EDF+ or CSV recording"),
    dataset_source: str = Form("upload", description="upload | chb-mit | tusz | other"),
    subject_ref: str | None = Form(None, description="Local subject code, no names"),
    sampling_rate: float | None = Form(
        None, description="Required for CSV: samples per second"
    ),
) -> RecordingDetail:
    source = dataset_source.strip().lower()
    if source not in DATASET_SOURCES:
        raise HTTPException(
            status_code=422,
            detail=f"dataset_source must be one of: {', '.join(sorted(DATASET_SOURCES))}.",
        )
    if subject_ref is not None:
        subject_ref = subject_ref.strip()[:64] or None

    try:
        stored = await store_upload(
            file, upload_root=_upload_root(), max_bytes=MAX_UPLOAD_BYTES
        )
    except UploadRejected as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.reason) from exc

    try:
        header = read_header(stored.path, stored.extension, sampling_rate)
    except EegReadError as exc:
        delete_stored(stored.recording_id, _upload_root())
        log.warning("Rejected %s: %s", stored.original_filename, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive
        delete_stored(stored.recording_id, _upload_root())
        log.exception("Unexpected failure while reading %s", stored.path)
        raise HTTPException(
            status_code=422, detail="The recording could not be read."
        ) from exc

    try:
        annotations = annotation_reader.read_annotations(stored.path, stored.extension)
    except EegReadError as exc:
        delete_stored(stored.recording_id, _upload_root())
        log.warning("Rejected %s: %s", stored.original_filename, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        recording = service.create_recording(
            db,
            stored=stored,
            header=header,
            dataset_source=source,
            subject_ref=subject_ref,
            annotations=annotations,
        )
    except Exception:
        delete_stored(stored.recording_id, _upload_root())
        log.exception("Could not save recording metadata")
        raise

    log.info(
        "Stored recording %s: %s channels, %.1f s at %.1f Hz, %s annotations",
        recording.id,
        header.channel_count,
        header.duration_seconds,
        header.sampling_frequency,
        len(annotations),
    )
    return service.detail(recording)


@router.get("", response_model=RecordingListResponse, summary="List recordings")
def list_recordings(
    db: DbSession,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> RecordingListResponse:
    rows, total = service.list_recordings(db, limit=limit, offset=offset)
    return RecordingListResponse(
        recordings=[summarize(row) for row in rows], total=total
    )


@router.get("/{recording_id}", response_model=RecordingDetail, summary="Recording metadata")
def get_recording(recording_id: str, db: DbSession) -> RecordingDetail:
    recording = service.get_recording(db, recording_id)
    if recording is None:
        raise HTTPException(status_code=404, detail="Recording not found.")
    return service.detail(recording)


@router.get(
    "/{recording_id}/compatibility",
    response_model=InferenceCompatibilityResponse,
    summary="Check recording compatibility with a registered model",
)
def get_inference_compatibility(
    recording_id: str,
    db: DbSession,
    model_name: str | None = Query(None),
) -> InferenceCompatibilityResponse:
    recording = service.get_recording(db, recording_id)
    if recording is None:
        raise HTTPException(status_code=404, detail="Recording not found.")
    try:
        entry = (
            registry.get_entry(model_name)
            if model_name
            else registry.active_entry()
        )
    except registry.RegistryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.reason) from exc
    if entry is None:
        detail = (
            f"Model '{model_name}' is not registered."
            if model_name
            else "No active model is registered."
        )
        raise HTTPException(status_code=409 if not model_name else 404, detail=detail)
    channel_info = service.channels_of(recording)
    report = predictor.compatibility_report(
        recording.file_format,
        recording.sampling_frequency,
        [channel.name for channel in channel_info],
        entry,
        duration_seconds=recording.duration_seconds,
        channel_sampling_frequencies={
            channel.name: channel.sampling_frequency for channel in channel_info
        },
        recording_warnings=service.detail(recording).channel_warnings,
    )
    return InferenceCompatibilityResponse(recording_id=recording.id, **report)


@router.get(
    "/{recording_id}/channels",
    response_model=ChannelsResponse,
    summary="Channel information",
)
def get_channels(recording_id: str, db: DbSession) -> ChannelsResponse:
    recording = service.get_recording(db, recording_id)
    if recording is None:
        raise HTTPException(status_code=404, detail="Recording not found.")
    channels = service.channels_of(recording)
    return ChannelsResponse(
        recording_id=recording.id,
        channel_count=len(channels),
        channels=channels,
    )


@router.get(
    "/{recording_id}/annotations",
    response_model=AnnotationsResponse,
    summary="Expert annotations stored in the database",
)
def get_annotations(recording_id: str, db: DbSession) -> AnnotationsResponse:
    recording = service.get_recording(db, recording_id)
    if recording is None:
        raise HTTPException(status_code=404, detail="Recording not found.")
    rows = service.annotations_of(db, recording.id)
    return _annotations_response(recording, rows)


@router.post(
    "/{recording_id}/annotations",
    response_model=AnnotationsResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Add a researcher annotation without replacing imported labels",
)
def add_annotation(
    recording_id: str,
    payload: AnnotationCreateRequest,
    db: DbSession,
) -> AnnotationsResponse:
    recording = service.get_recording(db, recording_id)
    if recording is None:
        raise HTTPException(status_code=404, detail="Recording not found.")
    end = payload.onset + payload.duration
    if recording.duration_seconds is not None and end > recording.duration_seconds:
        raise HTTPException(
            status_code=422,
            detail="The annotation must end within the recording duration.",
        )
    service.add_researcher_annotation(
        db,
        recording,
        onset=payload.onset,
        duration=payload.duration,
        description=payload.description.strip(),
    )
    return _annotations_response(recording, service.annotations_of(db, recording.id))


@router.delete(
    "/{recording_id}/annotations/{annotation_id}",
    response_model=AnnotationsResponse,
    summary="Delete a researcher-added annotation",
)
def remove_annotation(
    recording_id: str,
    annotation_id: str,
    db: DbSession,
) -> AnnotationsResponse:
    recording = service.get_recording(db, recording_id)
    if recording is None:
        raise HTTPException(status_code=404, detail="Recording not found.")
    result = service.delete_researcher_annotation(db, recording_id, annotation_id)
    if result == "missing":
        raise HTTPException(status_code=404, detail="Researcher annotation not found.")
    if result == "protected":
        raise HTTPException(
            status_code=409,
            detail=(
                "Imported annotations are preserved; only researcher-added "
                "annotations can be deleted."
            ),
        )
    return _annotations_response(recording, service.annotations_of(db, recording.id))


@router.post(
    "/{recording_id}/annotations/import",
    response_model=AnnotationsResponse,
    summary="Read EDF or CHB-MIT summary annotations into the database",
)
def import_annotations(
    recording_id: str,
    db: DbSession,
    source: Literal["auto", "edf", "chbmit_summary"] = Query("auto"),
) -> AnnotationsResponse:
    recording, path = _processing_target(db, recording_id)
    items: list[dict] = []
    origin = "edf"
    if source in {"auto", "edf"}:
        try:
            items = annotation_reader.read_annotations(path, path.suffix.lower())
        except EegReadError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if source == "chbmit_summary" or (source == "auto" and not items):
        try:
            summary_items = _chbmit_summary_items(recording)
        except DatasetError as exc:
            if source == "chbmit_summary":
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            summary_items = None
        if summary_items is not None:
            items = summary_items
            origin = "chbmit-summary"
    rows = service.replace_annotations(
        db, recording, items, source=origin if items else "edf"
    )
    log.info("Imported %s annotations for recording %s", len(rows), recording.id)
    if origin == "chbmit-summary":
        label = "CHB-MIT summary file"
    elif source != "auto" or items:
        label = "EDF+ file"
    else:
        label = "EDF+ file or CHB-MIT summary"
    return _annotations_response(recording, rows, import_label=label)


@router.get(
    "/{recording_id}/signal",
    response_model=SignalWindowResponse,
    summary="Filtered signal view for the workstation",
)
def get_signal_view(
    recording_id: str,
    db: DbSession,
    start_seconds: float = Query(0.0, ge=0.0, description="View start, in seconds"),
    duration_seconds: float = Query(10.0, gt=0.0, le=120.0, description="View length"),
    low_cut: float = Query(0.5, ge=0.0, le=200.0),
    high_cut: float = Query(40.0, gt=0.0, le=500.0),
    notch_freq: float | None = Query(None, gt=0.0, le=500.0),
    normalisation: Literal["none", "zscore", "robust"] = Query("none"),
    channels: str | None = Query(None, description="Comma-separated channel names"),
    max_points: int = Query(2000, ge=100, le=20000, description="Display points per channel"),
) -> SignalWindowResponse:
    recording, path = _processing_target(db, recording_id)
    config = ProcessingConfig(
        low_cut=low_cut,
        high_cut=high_cut,
        notch_freq=notch_freq,
        normalisation=normalisation,
    )
    try:
        return processing.signal_window(
            path,
            path.suffix.lower(),
            recording.sampling_frequency or 0.0,
            recording.id,
            config=config,
            start_seconds=start_seconds,
            duration_seconds=duration_seconds,
            channels=_split_channels(channels),
            max_points=max_points,
        )
    except ProcessingError as exc:
        raise HTTPException(status_code=422, detail=exc.reason) from exc


@router.post(
    "/{recording_id}/segment",
    response_model=SegmentResponse,
    summary="Segment a recording into windows with band-power features",
)
def segment(
    recording_id: str,
    payload: SegmentRequest,
    db: DbSession,
) -> SegmentResponse:
    recording, path = _processing_target(db, recording_id)
    config = ProcessingConfig(
        low_cut=payload.low_cut,
        high_cut=payload.high_cut,
        notch_freq=payload.notch_freq,
        normalisation=payload.normalisation,
    )
    try:
        result = processing.segment_recording(
            path,
            path.suffix.lower(),
            recording.sampling_frequency or 0.0,
            recording.id,
            config=config,
            window_seconds=payload.window_seconds,
            overlap=payload.overlap,
            channels=payload.channels,
        )
    except ProcessingError as exc:
        raise HTTPException(status_code=422, detail=exc.reason) from exc

    service.record_processing(
        db,
        recording,
        config=config.model_dump(),
        window_seconds=payload.window_seconds,
        overlap=payload.overlap,
        window_count=result.window_count,
    )
    log.info(
        "Segmented recording %s: %s windows of %s s",
        recording.id,
        result.window_count,
        payload.window_seconds,
    )
    return result


@router.delete(
    "/{recording_id}",
    response_model=DeleteResponse,
    summary="Delete a recording and its file",
)
def remove_recording(recording_id: str, db: DbSession) -> DeleteResponse:
    recording = service.get_recording(db, recording_id)
    if recording is None:
        raise HTTPException(status_code=404, detail="Recording not found.")
    service.delete_recording(db, recording)
    log.info("Deleted recording %s", recording_id)
    return DeleteResponse(deleted=True, recording_id=recording_id)
