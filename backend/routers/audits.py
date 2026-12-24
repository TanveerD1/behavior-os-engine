"""Psychometric & NLP survey audit routes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import AuditRun, Workspace, get_db
from backend.engines.nlp_friction_engine import extract_friction_themes
from backend.engines.psychometric_engine import run_psychometric_audit
from backend.engines.report_compiler import compile_boardroom_memo_pdf
from backend.routers.workspaces import require_workspace
from backend.schemas import AuditRunResponse, SurveyAuditRequest

router = APIRouter(prefix="/v1/audits", tags=["Psychometric & NLP Audits"])


def _load_demo_survey_and_text() -> tuple[pd.DataFrame, list[str]]:
    """Load bundled synthetic enterprise survey and open-ended feedback text."""
    data_dir = Path(get_settings().data_dir)
    survey_path = data_dir / "enterprise_survey.csv"
    text_path = data_dir / "enterprise_feedback_text.csv"
    if not survey_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Demo survey CSV not found. Run `python data/generate_enterprise_demo.py` first.",
        )
    survey_df = pd.read_csv(survey_path)
    texts: list[str] = []
    if text_path.exists():
        text_df = pd.read_csv(text_path)
        if "feedback_text" in text_df.columns:
            texts = text_df["feedback_text"].dropna().astype(str).tolist()
    return survey_df, texts


@router.post("/survey", response_model=AuditRunResponse, status_code=status.HTTP_201_CREATED)
def run_survey_audit(
    payload: SurveyAuditRequest,
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> AuditRunResponse:
    """Execute psychometric audit, optional 2PL IRT calibration, and NLP friction extraction."""
    if workspace.runs_used >= workspace.monthly_run_quota:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Monthly workspace run quota exceeded.",
        )

    texts: list[str] = []
    if payload.records is not None and len(payload.records) > 0:
        df = pd.DataFrame(payload.records)
        if payload.text_column in df.columns:
            texts = df[payload.text_column].dropna().astype(str).tolist()
    elif payload.use_demo_data:
        df, texts = _load_demo_survey_and_text()
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide inline `records` or set `use_demo_data=true`.",
        )

    try:
        psych_res = run_psychometric_audit(
            df=df,
            item_columns=payload.item_columns,
            reverse_items=payload.reverse_items,
            construct_map=payload.construct_map,
            completion_time_col=payload.completion_time_col,
            speeder_threshold_seconds=payload.speeder_threshold_seconds,
            scale_min=payload.scale_min,
            scale_max=payload.scale_max,
            run_irt=payload.run_irt,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    summary = {"psychometrics": psych_res.summary}
    nlp_summary = None
    if payload.run_nlp and len(texts) >= max(6, payload.n_topics):
        nlp_res = extract_friction_themes(texts, n_topics=payload.n_topics)
        nlp_summary = nlp_res.summary
        summary["nlp_friction"] = nlp_summary

    artifact_path: str | None = None
    if payload.generate_pdf:
        pdf_out = Path(get_settings().artifacts_dir) / f"survey_audit_{workspace.slug}.pdf"
        artifact_path = str(
            compile_boardroom_memo_pdf(
                output_path=pdf_out,
                client_name=workspace.name,
                psychometric_summary=psych_res.summary,
                nlp_summary=nlp_summary,
            )
        )

    run = AuditRun(
        workspace_id=workspace.id,
        run_type="survey_audit",
        status="completed",
        title=payload.title,
        input_rows=int(len(df)),
        summary_metrics=summary,
        artifact_path=artifact_path,
    )
    workspace.runs_used += 1
    db.add(run)
    db.commit()
    db.refresh(run)
    return AuditRunResponse.model_validate(run)


@router.get("", response_model=list[AuditRunResponse])
def list_survey_audits(
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> list[AuditRunResponse]:
    """List recent survey audit runs belonging to the authenticated workspace."""
    rows = db.execute(
        select(AuditRun)
        .where(AuditRun.workspace_id == workspace.id, AuditRun.run_type == "survey_audit")
        .order_by(AuditRun.created_at.desc())
        .limit(50)
    ).scalars().all()
    return [AuditRunResponse.model_validate(r) for r in rows]


@router.get("/{run_id}", response_model=AuditRunResponse)
def get_survey_audit(
    run_id: str,
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> AuditRunResponse:
    """Fetch a single persisted survey audit run by ID."""
    run = db.execute(
        select(AuditRun).where(AuditRun.id == run_id, AuditRun.workspace_id == workspace.id)
    ).scalar_one_or_none()
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audit run not found.")
    return AuditRunResponse.model_validate(run)
