"""Report endpoints: list generated reports and download their PDF files."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.api.deps import DbSession
from app.db.models import Report
from app.reports import service as report_service
from app.schemas.reports import ReportListResponse, ReportSummary

router = APIRouter()


@router.get(
    "",
    response_model=ReportListResponse,
    summary="List generated reports",
)
def list_reports(db: DbSession) -> ReportListResponse:
    rows = report_service.list_reports(db)
    return ReportListResponse(
        reports=[ReportSummary(**row) for row in rows],
        total=len(rows),
    )


@router.get(
    "/{report_id}/download",
    summary="Download a generated PDF report",
)
def download_report(report_id: str, db: DbSession) -> FileResponse:
    report = db.get(Report, report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    try:
        path = report_service.report_file_path(report)
    except report_service.ReportError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=f"neuroguard-report-{report.id[:8]}.pdf",
    )
