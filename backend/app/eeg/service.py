"""Recording records: create, read and delete.

The database keeps descriptive metadata. The signal file stays on disk and is
opened again when a later step needs the samples.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import AuditLog, ExpertAnnotation, Recording
from app.eeg.loader import EegHeader
from app.eeg.storage import StoredFile, delete_stored
from app.schemas.eeg import ChannelResponse, RecordingDetail, RecordingSummary


def _metadata_payload(stored: StoredFile, header: EegHeader) -> dict:
    return {
        "size_bytes": stored.size_bytes,
        "sample_count": header.sample_count,
        "edf_variant": header.variant,
        "recorded_at": header.recorded_at.isoformat() if header.recorded_at else None,
        "channels": [
            {
                "name": channel.name,
                "kind": channel.kind,
                "unit": channel.unit,
                "sampling_frequency": channel.sampling_frequency,
            }
            for channel in header.channels
        ],
        "warnings": header.warnings,
    }


def _read_metadata(recording: Recording) -> dict:
    if not recording.recorded_metadata:
        return {}
    try:
        return json.loads(recording.recorded_metadata)
    except json.JSONDecodeError:
        return {}


def create_recording(
    db: Session,
    *,
    stored: StoredFile,
    header: EegHeader,
    dataset_source: str,
    subject_ref: str | None,
    annotations: list[dict] | None = None,
) -> Recording:
    recording = Recording(
        id=stored.recording_id,
        original_filename=stored.original_filename,
        storage_location=f"{stored.recording_id}/{stored.path.name}",
        file_format=header.file_format,
        sampling_frequency=header.sampling_frequency,
        channel_count=header.channel_count,
        duration_seconds=header.duration_seconds,
        dataset_source=dataset_source,
        subject_ref=subject_ref,
        processing_status="ready",
        checksum_sha256=stored.sha256,
        recorded_metadata=json.dumps(_metadata_payload(stored, header)),
    )
    db.add(recording)
    for item in annotations or []:
        db.add(
            ExpertAnnotation(
                recording_id=recording.id,
                onset=float(item["onset"]),
                duration=float(item["duration"]),
                end=float(item["end"]),
                description=str(item.get("description", ""))[:512],
                source="edf",
            )
        )
    db.add(
        AuditLog(
            action="recording.upload",
            resource_id=recording.id,
            detail=(
                f"{stored.original_filename} ({header.file_format}, "
                f"{header.channel_count} channels, {header.duration_seconds:.1f} s, "
                f"{len(annotations or [])} expert annotations)"
            ),
        )
    )
    db.commit()
    db.refresh(recording)
    return recording


def get_recording(db: Session, recording_id: str) -> Recording | None:
    return db.get(Recording, recording_id)


def list_recordings(db: Session, *, limit: int, offset: int) -> tuple[list[Recording], int]:
    total = db.scalar(select(func.count()).select_from(Recording)) or 0
    rows = db.scalars(
        select(Recording)
        .order_by(Recording.uploaded_at.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    return list(rows), int(total)


def summarize(recording: Recording) -> RecordingSummary:
    return RecordingSummary(
        id=recording.id,
        original_filename=recording.original_filename,
        file_format=recording.file_format,
        sampling_frequency=recording.sampling_frequency,
        channel_count=recording.channel_count,
        duration_seconds=recording.duration_seconds,
        dataset_source=recording.dataset_source,
        subject_ref=recording.subject_ref,
        processing_status=recording.processing_status,
        uploaded_at=recording.uploaded_at,
    )


def detail(recording: Recording) -> RecordingDetail:
    metadata = _read_metadata(recording)
    recorded_at = metadata.get("recorded_at")
    return RecordingDetail(
        **summarize(recording).model_dump(),
        size_bytes=metadata.get("size_bytes"),
        checksum_sha256=recording.checksum_sha256,
        recorded_at=datetime.fromisoformat(recorded_at) if recorded_at else None,
        channel_warnings=list(metadata.get("warnings") or []),
        storage_location=recording.storage_location,
    )


def channels_of(recording: Recording) -> list[ChannelResponse]:
    metadata = _read_metadata(recording)
    return [ChannelResponse(**channel) for channel in metadata.get("channels", [])]


def record_processing(
    db: Session,
    recording: Recording,
    *,
    config: dict,
    window_seconds: float,
    overlap: float,
    window_count: int,
) -> None:
    """Save the last processing run in the metadata. The signal file is untouched."""
    metadata = _read_metadata(recording)
    metadata["processing"] = {
        "config": config,
        "window_seconds": window_seconds,
        "overlap": overlap,
        "window_count": window_count,
        "processed_at": datetime.now(timezone.utc).isoformat(),
    }
    recording.recorded_metadata = json.dumps(metadata)
    recording.processing_status = "segmented"
    db.add(
        AuditLog(
            action="recording.segment",
            resource_id=recording.id,
            detail=f"{window_count} windows of {window_seconds:g} s",
        )
    )
    db.commit()


def annotations_of(db: Session, recording_id: str) -> list[ExpertAnnotation]:
    """Annotations stored for a recording, sorted by onset."""
    return list(
        db.scalars(
            select(ExpertAnnotation)
            .where(ExpertAnnotation.recording_id == recording_id)
            .order_by(ExpertAnnotation.onset, ExpertAnnotation.end, ExpertAnnotation.id)
        ).all()
    )


def replace_annotations(
    db: Session,
    recording: Recording,
    items: list[dict],
    *,
    source: str = "edf",
) -> list[ExpertAnnotation]:
    """Replace imported annotations while preserving researcher-added labels."""
    for old in db.scalars(
        select(ExpertAnnotation).where(
            ExpertAnnotation.recording_id == recording.id,
            ExpertAnnotation.source.in_(("edf", "chbmit-summary")),
        )
    ).all():
        db.delete(old)
    rows: list[ExpertAnnotation] = []
    for item in items:
        row = ExpertAnnotation(
            recording_id=recording.id,
            onset=float(item["onset"]),
            duration=float(item["duration"]),
            end=float(item["end"]),
            description=str(item.get("description", ""))[:512],
            source=source,
        )
        db.add(row)
        rows.append(row)
    db.add(
        AuditLog(
            action="recording.annotations_import",
            resource_id=recording.id,
            detail=f"{len(rows)} annotations from {source}",
        )
    )
    db.commit()
    return rows


def add_researcher_annotation(
    db: Session,
    recording: Recording,
    *,
    onset: float,
    duration: float,
    description: str,
) -> ExpertAnnotation:
    row = ExpertAnnotation(
        recording_id=recording.id,
        onset=onset,
        duration=duration,
        end=onset + duration,
        description=description[:512],
        source="researcher",
    )
    db.add(row)
    db.add(
        AuditLog(
            action="recording.annotation_add",
            resource_id=recording.id,
            detail=f"Researcher annotation at {onset:g}s for {duration:g}s",
        )
    )
    db.commit()
    db.refresh(row)
    return row


def delete_researcher_annotation(
    db: Session, recording_id: str, annotation_id: str
) -> str:
    row = db.get(ExpertAnnotation, annotation_id)
    if row is None or row.recording_id != recording_id:
        return "missing"
    if row.source != "researcher":
        return "protected"
    db.add(
        AuditLog(
            action="recording.annotation_delete",
            resource_id=recording_id,
            detail=f"Researcher annotation {annotation_id}",
        )
    )
    db.delete(row)
    db.commit()
    return "deleted"


def signal_path(recording: Recording) -> Path:
    """Absolute path of the stored signal file, resolved inside the upload dir."""
    upload_root = settings.resolve(settings.upload_dir)
    return (upload_root / recording.storage_location).resolve()


def delete_recording(db: Session, recording: Recording) -> None:
    for row in db.scalars(
        select(ExpertAnnotation).where(
            ExpertAnnotation.recording_id == recording.id
        )
    ).all():
        db.delete(row)
    delete_stored(recording.id, settings.resolve(settings.upload_dir))
    db.add(
        AuditLog(
            action="recording.delete",
            resource_id=recording.id,
            detail=recording.original_filename,
        )
    )
    db.delete(recording)
    db.commit()
