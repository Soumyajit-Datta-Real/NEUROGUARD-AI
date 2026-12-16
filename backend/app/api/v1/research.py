"""Research analytics endpoints backed by stored evaluation runs."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import func, select

from app.api.deps import DbSession
from app.db.models import ResearchEvaluation
from app.schemas.research import (
    EvaluationDetail,
    EvaluationSummary,
    ModelComparisonRow,
    ResearchMetricsResponse,
)

router = APIRouter()

NO_EVALUATION_NOTE = (
    "No evaluation has been stored yet. Run the evaluation script to write "
    "real metrics to the database."
)


def _payload(row: ResearchEvaluation) -> dict[str, Any]:
    try:
        value = json.loads(row.metrics or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _summary(
    row: ResearchEvaluation, payload: dict[str, Any] | None = None
) -> EvaluationSummary:
    payload = _payload(row) if payload is None else payload
    return EvaluationSummary(
        id=row.id,
        model_name=row.model_name,
        model_version=row.model_version,
        architecture=row.architecture,
        dataset=row.dataset,
        partition=row.partition,
        seed=row.seed,
        split_seed=row.split_seed,
        threshold=row.threshold,
        processing_seconds=row.processing_seconds,
        created_at=row.created_at,
        headline=payload.get("headline") if isinstance(payload.get("headline"), dict) else {},
    )


@router.get(
    "/metrics",
    response_model=ResearchMetricsResponse,
    summary="Stored research evaluation metrics and model comparison",
)
def research_metrics(
    db: DbSession,
    evaluation_id: str | None = Query(None, description="Evaluation to show in detail"),
    limit: int = Query(50, ge=1, le=200),
) -> ResearchMetricsResponse:
    rows = db.scalars(
        select(ResearchEvaluation)
        .order_by(ResearchEvaluation.created_at.desc(), ResearchEvaluation.id.desc())
        .limit(limit)
    ).all()
    total = int(db.scalar(select(func.count()).select_from(ResearchEvaluation)) or 0)

    selected_row: ResearchEvaluation | None = None
    if evaluation_id:
        selected_row = db.get(ResearchEvaluation, evaluation_id)
        if selected_row is None:
            raise HTTPException(status_code=404, detail="Evaluation not found.")
    elif rows:
        selected_row = rows[0]

    seen_models: set[str] = set()
    comparison: list[ModelComparisonRow] = []
    for row in rows:
        if row.model_name in seen_models:
            continue
        seen_models.add(row.model_name)
        payload = _payload(row)
        comparison.append(
            ModelComparisonRow(
                evaluation_id=row.id,
                model_name=row.model_name,
                model_version=row.model_version,
                seed=row.seed,
                threshold=row.threshold,
                processing_seconds=row.processing_seconds,
                created_at=row.created_at,
                headline=payload.get("headline")
                if isinstance(payload.get("headline"), dict)
                else {},
            )
        )

    selected: EvaluationDetail | None = None
    if selected_row is not None:
        payload = _payload(selected_row)
        summary = _summary(selected_row, payload)
        selected = EvaluationDetail(
            **summary.model_dump(),
            confidence_intervals=payload.get("confidence_intervals")
            if isinstance(payload.get("confidence_intervals"), dict)
            else None,
            metrics=payload,
        )

    return ResearchMetricsResponse(
        total=total,
        latest_evaluation_id=rows[0].id if rows else None,
        evaluations=[_summary(row) for row in rows],
        selected=selected,
        comparison=comparison,
        note=None if rows else NO_EVALUATION_NOTE,
    )
