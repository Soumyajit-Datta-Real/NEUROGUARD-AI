"""Generate PDF reports from completed analyses and their stored evidence."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import (
    Analysis,
    AuditLog,
    CandidateEvent,
    Recording,
    Report,
    WindowScore,
)
from app.eeg import annotations as annotation_reader
from app.eeg import service as eeg_service

DISCLAIMER = "Research finding only. Not a medical diagnosis."
_MAX_TABLE_ROWS = 50
_MAX_EVENT_ROWS = 200

NAVY = colors.HexColor("#1e3a5f")
GRID = colors.HexColor("#c7d0db")
HEADER_FILL = colors.HexColor("#e8edf3")
ROW_FILL = colors.HexColor("#f7f9fb")


class ReportError(Exception):
    """A report request that cannot be completed."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _parse_json(text: str | None) -> dict[str, Any]:
    if not text:
        return {}
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _channel_contributions(text: str | None) -> list[dict[str, Any]] | None:
    if not text:
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, list):
        return None
    return [item for item in value if isinstance(item, dict)]


def _channel_text(channels: list[dict[str, Any]] | None) -> str:
    if not channels:
        return "-"
    parts = []
    for item in channels[:5]:
        name = item.get("channel", "?")
        share = item.get("share")
        if isinstance(share, (int, float)):
            parts.append(f"{name} ({share * 100:.1f}%)")
        else:
            parts.append(str(name))
    return ", ".join(parts)


def _format_number(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _format_percent(value: Any) -> str:
    if value is None:
        return "-"
    return f"{float(value) * 100:.1f}%"


def _format_span(start: Any, end: Any) -> str:
    if start is None or end is None:
        return "-"
    return f"{float(start):.2f} - {float(end):.2f} s"


def _format_datetime(value: datetime | None) -> str:
    if value is None:
        return "-"
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _elapsed_seconds(started: datetime | None, completed: datetime | None) -> float | None:
    if started is None or completed is None:
        return None
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    if completed.tzinfo is None:
        completed = completed.replace(tzinfo=timezone.utc)
    return max(0.0, (completed - started).total_seconds())


def _event_dicts(events: list[CandidateEvent]) -> list[dict[str, Any]]:
    return [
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


def _window_result(
    annotations: list[dict[str, Any]],
    window_rows: list[WindowScore],
    threshold: float | None,
) -> dict[str, Any]:
    if not annotations:
        return annotation_reader.unavailable_window_comparison(
            threshold=threshold,
            total_windows=len(window_rows),
            note=(
                "No expert annotation is stored for this recording, so no window "
                "comparison was made."
            ),
        )
    if not window_rows:
        return annotation_reader.unavailable_window_comparison(
            threshold=threshold,
            total_windows=0,
            note="This analysis has no stored window scores.",
        )
    if threshold is None:
        return annotation_reader.unavailable_window_comparison(
            threshold=None,
            total_windows=len(window_rows),
            note="The analysis has no saved threshold, so windows cannot be labelled.",
        )
    windows = [
        {
            "onset": row.onset,
            "end": row.end,
            "probability": row.probability,
            "smoothed_probability": row.smoothed_probability,
            "positive": row.positive,
        }
        for row in window_rows
    ]
    return annotation_reader.compare_windows(
        windows,
        annotations,
        threshold=float(threshold),
        window_overlap_fraction=0.5,
    )


def _analysis_rows(db: Session, analysis_id: str) -> tuple[Analysis, Recording]:
    row = db.execute(
        select(Analysis, Recording)
        .join(Recording, Analysis.recording_id == Recording.id)
        .where(Analysis.id == analysis_id)
    ).first()
    if row is None:
        raise ReportError("Analysis not found.", 404)
    return row


def _build_context(
    db: Session, analysis: Analysis, recording: Recording
) -> dict[str, Any]:
    if analysis.analysis_status != "completed":
        raise ReportError("Only a completed analysis can be reported.", 409)

    metadata = _parse_json(analysis.processing_configuration)
    model = metadata.get("model") if isinstance(metadata.get("model"), dict) else {}
    provenance = (
        metadata.get("recording_provenance")
        if isinstance(metadata.get("recording_provenance"), dict)
        else {}
    )
    scoring = metadata.get("scoring") if isinstance(metadata.get("scoring"), dict) else {}
    threshold = scoring.get("threshold")
    if threshold is None and model.get("threshold") is not None:
        threshold = model.get("threshold")
    threshold_value = float(threshold) if threshold is not None else None

    events = db.scalars(
        select(CandidateEvent)
        .where(CandidateEvent.analysis_id == analysis.id)
        .order_by(CandidateEvent.start_time, CandidateEvent.id)
    ).all()
    event_dicts = _event_dicts(list(events))
    annotation_rows = [
        item
        for item in eeg_service.annotations_of(db, recording.id)
        if item.source != "researcher"
    ]
    annotation_dicts = [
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
    event_comparison = annotation_reader.compare_intervals(event_dicts, annotation_dicts)
    window_rows = list(
        db.scalars(
            select(WindowScore)
            .where(WindowScore.analysis_id == analysis.id)
            .order_by(WindowScore.onset, WindowScore.id)
        ).all()
    )
    window_comparison = _window_result(annotation_dicts, window_rows, threshold_value)

    return {
        "generated_at": datetime.now(timezone.utc),
        "analysis": {
            "id": analysis.id,
            "status": analysis.analysis_status,
            "started_at": analysis.started_at,
            "completed_at": analysis.completed_at,
            "processing_seconds": _elapsed_seconds(
                analysis.started_at, analysis.completed_at
            ),
        },
        "recording": {
            "id": recording.id,
            "filename": recording.original_filename,
            "format": recording.file_format,
            "duration_seconds": recording.duration_seconds,
            "sampling_frequency": recording.sampling_frequency,
            "channel_count": recording.channel_count,
            "dataset_source": recording.dataset_source,
            "subject_ref": recording.subject_ref,
            "checksum_sha256": provenance.get(
                "checksum_sha256", recording.checksum_sha256
            ),
        },
        "provenance": {
            **provenance,
            "transformations_applied": provenance.get("transformations_applied", []),
        },
        "model": model,
        "scoring": scoring,
        "quality": scoring.get("quality") if isinstance(scoring.get("quality"), dict) else {},
        "events": event_dicts,
        "annotations": annotation_dicts,
        "event_comparison": event_comparison,
        "window_comparison": window_comparison,
    }


def build_report_context(db: Session, analysis_id: str) -> dict[str, Any]:
    """Collect the real stored evidence for one completed analysis."""
    analysis, recording = _analysis_rows(db, analysis_id)
    return _build_context(db, analysis, recording)


def _styles() -> dict[str, ParagraphStyle]:
    base = ParagraphStyle(
        "body",
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.black,
        spaceAfter=4,
    )
    return {
        "title": ParagraphStyle(
            "title",
            parent=base,
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=21,
            textColor=NAVY,
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", parent=base, fontSize=8, leading=10, textColor=colors.HexColor("#555555")
        ),
        "heading": ParagraphStyle(
            "heading",
            parent=base,
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=NAVY,
            spaceBefore=10,
            spaceAfter=5,
        ),
        "body": base,
        "small": ParagraphStyle(
            "small", parent=base, fontSize=8, leading=10, textColor=colors.HexColor("#444444")
        ),
        "cell": ParagraphStyle(
            "cell", parent=base, fontSize=7.6, leading=9.6, spaceAfter=0
        ),
        "cell_bold": ParagraphStyle(
            "cell_bold",
            parent=base,
            fontName="Helvetica-Bold",
            fontSize=7.6,
            leading=9.6,
            spaceAfter=0,
        ),
    }


def _paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(text), style)


def _table(
    rows: list[list[Any]],
    widths: list[float],
    styles: dict[str, ParagraphStyle],
    *,
    header: bool = True,
) -> Table:
    rendered = []
    for row_index, row in enumerate(rows):
        line = []
        for cell in row:
            if isinstance(cell, Paragraph):
                line.append(cell)
            else:
                style = (
                    styles["cell_bold"]
                    if header and row_index == 0
                    else styles["cell"]
                )
                line.append(Paragraph(escape(str(cell)), style))
        rendered.append(line)
    table = Table(
        rendered,
        colWidths=widths,
        repeatRows=1 if header else 0,
        hAlign="LEFT",
    )
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.3, GRID),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), HEADER_FILL),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_FILL]),
            ]
        )
    else:
        commands.append(
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, ROW_FILL])
        )
    table.setStyle(TableStyle(commands))
    return table


def _key_values(
    rows: list[tuple[str, Any]],
    styles: dict[str, ParagraphStyle],
    widths: list[float],
) -> Table:
    rendered = [
        [
            Paragraph(escape(str(label)), styles["cell_bold"]),
            _paragraph(
                str(value) if value is not None and str(value) != "" else "-",
                styles["cell"],
            ),
        ]
        for label, value in rows
    ]
    table = Table(rendered, colWidths=widths, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.3, GRID),
                ("BACKGROUND", (0, 0), (0, -1), HEADER_FILL),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.3)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(18 * mm, 11 * mm, f"NEUROGUARD AI | {DISCLAIMER}")
    canvas.drawRightString(A4[0] - 18 * mm, 11 * mm, f"Page {doc.page}")
    canvas.restoreState()


def render_report_pdf(context: dict[str, Any]) -> bytes:
    """Render one analysis context to PDF bytes using ReportLab."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
        title="NEUROGUARD AI EEG Research Report",
        author="NEUROGUARD AI",
        subject=DISCLAIMER,
    )
    styles = _styles()
    content_width = A4[0] - 36 * mm
    key_widths = [45 * mm, content_width - 45 * mm]
    story: list[Any] = []

    story.append(_paragraph("NEUROGUARD AI - EEG Research Report", styles["title"]))
    story.append(
        _paragraph(
            "Generated "
            + context["generated_at"].astimezone(timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            ),
            styles["subtitle"],
        )
    )
    story.append(Spacer(1, 5))
    disclaimer = Table(
        [
            [
                Paragraph(
                    escape(
                        "Research finding only. Not a medical diagnosis. "
                        "This report supports research review of a stored EEG "
                        "recording. It must not be used as a clinical diagnosis, "
                        "triage decision or treatment guide."
                    ),
                    styles["cell_bold"],
                )
            ]
        ],
        colWidths=[content_width],
        hAlign="LEFT",
    )
    disclaimer.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff4e5")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#d9822b")),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(disclaimer)

    recording = context["recording"]
    model = context["model"]
    analysis = context["analysis"]
    scoring = context["scoring"]

    story.append(_paragraph("Recording and model", styles["heading"]))
    story.append(
        _key_values(
            [
                ("Recording file", recording["filename"]),
                ("Recording ID", recording["id"]),
                (
                    "Format / duration",
                    f"{recording['format']} / {_format_number(recording['duration_seconds'], 1)} s",
                ),
                (
                    "Sampling frequency / channels",
                    f"{_format_number(recording['sampling_frequency'], 1)} Hz / "
                    f"{_format_number(recording['channel_count'], 0)}",
                ),
                ("Dataset source", recording["dataset_source"]),
                ("Subject reference", recording["subject_ref"] or "-"),
                ("Analysis ID", analysis["id"]),
                ("Model", f"{model.get('model_name', '-')} v{model.get('version', '-')}"),
                ("Architecture", model.get("architecture", "-")),
                ("Training dataset", model.get("training_dataset", "-")),
                ("Research status", model.get("research_status", "experimental")),
                (
                    "Experimental acknowledgement",
                    "yes" if model.get("experimental_acknowledged") else "no",
                ),
            ],
            styles,
            key_widths,
        )
    )

    provenance = context["provenance"]
    transformations = provenance.get("transformations_applied")
    if not isinstance(transformations, list):
        transformations = []
    story.append(_paragraph("Input provenance", styles["heading"]))
    story.append(
        _key_values(
            [
                ("Recording SHA-256", recording.get("checksum_sha256") or "-"),
                (
                    "Channels used",
                    ", ".join(
                        str(item)
                        for item in (
                            provenance.get("channels")
                            if isinstance(provenance.get("channels"), list)
                            else []
                        )
                    )
                    or "-",
                ),
                (
                    "Applied transformations",
                    ", ".join(str(item) for item in transformations) or "None",
                ),
                (
                    "Research status rationale",
                    model.get("research_status_rationale", "-"),
                ),
            ],
            styles,
            key_widths,
        )
    )

    event_config = model.get("event_config") if isinstance(model.get("event_config"), dict) else {}
    quality = context["quality"]
    processing = analysis["processing_seconds"]
    story.append(_paragraph("Analysis summary", styles["heading"]))
    story.append(
        _key_values(
            [
                ("Status", analysis["status"]),
                ("Started", _format_datetime(analysis["started_at"])),
                ("Completed", _format_datetime(analysis["completed_at"])),
                (
                    "Processing time",
                    f"{processing:.2f} s" if processing is not None else "not recorded",
                ),
                ("Decision threshold", _format_number(scoring.get("threshold"), 4)),
                (
                    "Event rule",
                    "smooth windows: "
                    f"{event_config.get('smooth_windows', '-')}; minimum event: "
                    f"{event_config.get('min_event_seconds', '-')} s; merge gap: "
                    f"{event_config.get('merge_gap_seconds', '-')} s",
                ),
                ("Windows scored", scoring.get("windows_scored", "-")),
                ("Positive windows", scoring.get("positive_windows", "-")),
                (
                    "Max / mean smoothed probability",
                    f"{_format_number(scoring.get('max_smoothed_probability'), 4)} / "
                    f"{_format_number(scoring.get('mean_smoothed_probability'), 4)}",
                ),
                ("Candidate events", len(context["events"])),
                ("Events per hour", _format_number(scoring.get("events_per_hour"), 3)),
            ],
            styles,
            key_widths,
        )
    )

    story.append(_paragraph("Signal quality", styles["heading"]))
    if quality:
        warnings = quality.get("warnings") if isinstance(quality.get("warnings"), list) else []
        story.append(
            _key_values(
                [
                    ("Windows checked", quality.get("windows_checked", "-")),
                    ("Flagged windows", quality.get("flagged_windows", "-")),
                    ("Flat-channel window checks", quality.get("flat_window_count", "-")),
                    (
                        "High-amplitude window checks",
                        quality.get("high_amplitude_window_count", "-"),
                    ),
                ],
                styles,
                key_widths,
            )
        )
        story.append(Spacer(1, 4))
        if warnings:
            for warning in warnings:
                story.append(_paragraph(f"- {warning}", styles["small"]))
        else:
            story.append(_paragraph("No signal-quality warnings were recorded.", styles["small"]))
    else:
        story.append(_paragraph("No signal-quality summary is stored for this analysis.", styles["small"]))

    stories = context["events"]
    story.append(_paragraph("Candidate events", styles["heading"]))
    if not stories:
        story.append(_paragraph("No candidate seizure events were detected.", styles["small"]))
    else:
        rows = [["#", "Start-end", "Score", "Uncertainty", "Top channels"]]
        for index, event in enumerate(stories[:_MAX_EVENT_ROWS], start=1):
            rows.append(
                [
                    index,
                    _format_span(event["start_time"], event["end_time"]),
                    _format_number(event["model_score"], 4),
                    _format_number(event["uncertainty"], 4),
                    _channel_text(event.get("relevant_channels")),
                ]
            )
        story.append(
            _table(
                rows,
                [10 * mm, 34 * mm, 18 * mm, 22 * mm, content_width - 84 * mm],
                styles,
            )
        )
        if len(stories) > _MAX_EVENT_ROWS:
            story.append(
                _paragraph(
                    f"Showing the first {_MAX_EVENT_ROWS} of {len(stories)} candidate events.",
                    styles["small"],
                )
            )

    event_comparison = context["event_comparison"]
    window_comparison = context["window_comparison"]
    summary = event_comparison["summary"]
    story.append(_paragraph("Expert annotation comparison", styles["heading"]))
    if not context["annotations"]:
        story.append(
            _paragraph(
                "No expert annotation is stored for this recording. Import annotations "
                "from the EDF+ file or a CHB-MIT summary to enable comparison.",
                styles["small"],
            )
        )
    else:
        story.append(
            _key_values(
                [
                    ("Expert annotations", summary["annotations"]),
                    ("Candidate events", summary["events"]),
                    ("Matched annotations", summary["matched_annotations"]),
                    ("Missed annotations", summary["missed_annotations"]),
                    ("Matched events", summary["matched_events"]),
                    ("Extra events", summary["extra_events"]),
                ],
                styles,
                key_widths,
            )
        )
        story.append(Spacer(1, 4))
        story.append(_paragraph(event_comparison["rule"], styles["small"]))
        matches = event_comparison["matches"]
        if matches:
            story.append(Spacer(1, 4))
            story.append(_paragraph("Matched pairs", styles["cell_bold"]))
            rows = [
                [
                    "#",
                    "Event (s)",
                    "Annotation (s)",
                    "Overlap (s)",
                    "Annotation coverage",
                    "Event coverage",
                    "Description",
                ]
            ]
            for index, match in enumerate(matches[:_MAX_TABLE_ROWS], start=1):
                rows.append(
                    [
                        index,
                        _format_span(match["event_start"], match["event_end"]),
                        _format_span(match["annotation_onset"], match["annotation_end"]),
                        _format_number(match["overlap_seconds"], 2),
                        _format_percent(match["annotation_coverage"]),
                        _format_percent(match["event_coverage"]),
                        match.get("description", ""),
                    ]
                )
            story.append(
                _table(
                    rows,
                    [
                        8 * mm,
                        26 * mm,
                        28 * mm,
                        16 * mm,
                        22 * mm,
                        18 * mm,
                        content_width - 118 * mm,
                    ],
                    styles,
                )
            )
        missed = event_comparison["missed_annotations"]
        if missed:
            story.append(Spacer(1, 4))
            story.append(_paragraph("Missed annotations", styles["cell_bold"]))
            rows = [["#", "Annotation (s)", "Description"]]
            for index, item in enumerate(missed[:_MAX_TABLE_ROWS], start=1):
                rows.append(
                    [
                        index,
                        _format_span(item["onset"], item["end"]),
                        item.get("description", ""),
                    ]
                )
            story.append(
                _table(rows, [8 * mm, 38 * mm, content_width - 46 * mm], styles)
            )
        extra = event_comparison["extra_events"]
        if extra:
            story.append(Spacer(1, 4))
            story.append(_paragraph("Extra candidate events", styles["cell_bold"]))
            rows = [["#", "Event (s)", "Score"]]
            for index, item in enumerate(extra[:_MAX_TABLE_ROWS], start=1):
                rows.append(
                    [
                        index,
                        _format_span(item["start_time"], item["end_time"]),
                        _format_number(item["model_score"], 4),
                    ]
                )
            story.append(_table(rows, [8 * mm, 46 * mm, content_width - 54 * mm], styles))

    story.append(Spacer(1, 4))
    story.append(_paragraph("Window-level comparison", styles["cell_bold"]))
    if window_comparison.get("available"):
        wc = window_comparison
        story.append(_paragraph(wc["rule"], styles["small"]))
        story.append(Spacer(1, 3))
        story.append(
            _key_values(
                [
                    ("Total windows", wc["total_windows"]),
                    ("Expert-positive windows", wc["expert_positive_windows"]),
                    ("AI-positive windows", wc["predicted_positive_windows"]),
                    (
                        "TP / FP / FN / TN",
                        f"{wc['true_positive']} / {wc['false_positive']} / "
                        f"{wc['false_negative']} / {wc['true_negative']}",
                    ),
                    ("Sensitivity", _format_percent(wc["sensitivity"])),
                    ("Precision", _format_percent(wc["precision"])),
                    ("Specificity", _format_percent(wc["specificity"])),
                    ("F1", _format_percent(wc["f1"])),
                    ("Accuracy", _format_percent(wc["accuracy"])),
                ],
                styles,
                key_widths,
            )
        )
    else:
        story.append(_paragraph(window_comparison.get("note") or "No window comparison.", styles["small"]))

    story.append(_paragraph("Limitations", styles["heading"]))
    for line in (
        "This report contains a research finding only. It is not a medical diagnosis.",
        "Model scores and candidate events are statistical outputs. They can be wrong, "
        "including false alarms and missed seizures.",
        "Signal quality flags describe simple amplitude and flat-channel checks. They "
        "do not prove that a recording is free of artifact or suitable for clinical use.",
        "Expert annotation comparison depends on the stored annotation set and the "
        "displayed matching rules.",
        "A clinician must review the raw EEG and the original recording before any "
        "clinical interpretation.",
    ):
        story.append(_paragraph(f"- {line}", styles["small"]))

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue()


def _report_summary(
    report: Report,
    analysis: Analysis,
    recording: Recording,
    *,
    size_bytes: int | None = None,
) -> dict[str, Any]:
    metadata = _parse_json(analysis.processing_configuration)
    model = metadata.get("model") if isinstance(metadata.get("model"), dict) else {}
    return {
        "id": report.id,
        "analysis_id": report.analysis_id,
        "recording_id": recording.id,
        "recording_filename": recording.original_filename,
        "model_name": model.get("model_name"),
        "model_version": model.get("version"),
        "created_at": report.created_at,
        "download_url": f"{settings.api_v1_prefix}/reports/{report.id}/download",
        "size_bytes": size_bytes,
    }


def create_report(db: Session, analysis_id: str) -> dict[str, Any]:
    """Build and save a PDF report for one completed analysis."""
    analysis, recording = _analysis_rows(db, analysis_id)
    context = _build_context(db, analysis, recording)
    pdf = render_report_pdf(context)
    root = settings.resolve(settings.report_dir)
    root.mkdir(parents=True, exist_ok=True)
    report_id = str(uuid.uuid4())
    location = f"{report_id}.pdf"
    path = root / location
    try:
        path.write_bytes(pdf)
    except OSError as exc:
        raise ReportError(f"The report file could not be saved: {exc}", 500) from exc
    report = Report(
        id=report_id,
        analysis_id=analysis_id,
        report_location=location,
    )
    db.add(report)
    db.flush()
    db.add(
        AuditLog(
            action="report.create",
            resource_id=report.id,
            detail=f"analysis {analysis_id}",
        )
    )
    db.commit()
    db.refresh(report)
    return _report_summary(report, analysis, recording, size_bytes=len(pdf))


def list_reports(db: Session) -> list[dict[str, Any]]:
    rows = db.execute(
        select(Report, Analysis, Recording)
        .join(Analysis, Report.analysis_id == Analysis.id)
        .join(Recording, Analysis.recording_id == Recording.id)
        .order_by(Report.created_at.desc(), Report.id.desc())
    ).all()
    result = []
    for report, analysis, recording in rows:
        try:
            path = report_file_path(report)
            size = path.stat().st_size if path.is_file() else None
        except ReportError:
            size = None
        result.append(_report_summary(report, analysis, recording, size_bytes=size))
    return result


def report_file_path(report: Report) -> Path:
    root = settings.resolve(settings.report_dir).resolve()
    path = (root / report.report_location).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ReportError("Report file location is not valid.", 404) from exc
    if not path.is_file():
        raise ReportError("Report file not found on disk.", 404)
    return path
