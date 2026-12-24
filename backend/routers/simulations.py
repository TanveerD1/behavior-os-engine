"""Survival, T-Learner uplift, and budget ROI simulation routes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import AuditRun, ScoredCohort, Workspace, get_db
from backend.engines.causal_uplift_engine import run_causal_uplift_simulation
from backend.engines.report_compiler import compile_boardroom_memo_pdf
from backend.routers.workspaces import require_workspace
from backend.schemas import (
    AuditRunResponse,
    ScoredCohortResponse,
    SimulationRunDetailResponse,
    UpliftSimulationRequest,
)

router = APIRouter(prefix="/v1/simulations", tags=["Causal Uplift & ROI Simulations"])


def _load_demo_uplift_cohort() -> pd.DataFrame:
    """Load bundled synthetic enterprise retention experiment dataset."""
    cohort_path = Path(get_settings().data_dir) / "enterprise_uplift_cohort.csv"
    if not cohort_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Demo cohort CSV not found. Run `python data/generate_enterprise_demo.py` first.",
        )
    return pd.read_csv(cohort_path)


@router.post("/uplift", response_model=SimulationRunDetailResponse, status_code=status.HTTP_201_CREATED)
def run_uplift_simulation(
    payload: UpliftSimulationRequest,
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> SimulationRunDetailResponse:
    """Execute Kaplan-Meier survival + T-Learner uplift + ROI optimization and persist cohorts."""
    if workspace.runs_used >= workspace.monthly_run_quota:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Monthly workspace run quota exceeded.",
        )

    if payload.records is not None and len(payload.records) > 0:
        df = pd.DataFrame(payload.records)
    elif payload.use_demo_data:
        df = _load_demo_uplift_cohort()
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide inline `records` or set `use_demo_data=true`.",
        )

    try:
        sim_res = run_causal_uplift_simulation(
            df=df,
            feature_columns=payload.feature_columns,
            treatment_col=payload.treatment_col,
            outcome_col=payload.outcome_col,
            duration_col=payload.duration_col,
            friction_col=payload.friction_col,
            intervention_cost_usd=payload.intervention_cost_usd,
            retention_value_usd=payload.retention_value_usd,
            test_size=payload.test_size,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    artifact_path: str | None = None
    if payload.generate_pdf:
        pdf_out = Path(get_settings().artifacts_dir) / f"uplift_memo_{workspace.slug}.pdf"
        artifact_path = str(
            compile_boardroom_memo_pdf(
                output_path=pdf_out,
                client_name=workspace.name,
                uplift_summary=sim_res.summary,
            )
        )

    run = AuditRun(
        workspace_id=workspace.id,
        run_type="uplift_simulation",
        status="completed",
        title=payload.title,
        input_rows=int(len(df)),
        summary_metrics=sim_res.summary,
        artifact_path=artifact_path,
    )
    db.add(run)
    db.flush()

    persisted_cohorts: list[ScoredCohort] = []
    for row in sim_res.summary["cohorts"]:
        cohort = ScoredCohort(
            workspace_id=workspace.id,
            audit_run_id=run.id,
            segment_name=str(row["segment_name"]),
            user_count=int(row["user_count"]),
            share_pct=float(row["share_pct"]),
            mean_uplift=float(row["mean_uplift"]),
            expected_incremental_saves=float(row["expected_incremental_saves"]),
            recommended_action=str(row["recommended_action"]),
        )
        db.add(cohort)
        persisted_cohorts.append(cohort)

    workspace.runs_used += 1
    db.commit()
    db.refresh(run)
    for c in persisted_cohorts:
        db.refresh(c)

    return SimulationRunDetailResponse(
        run=AuditRunResponse.model_validate(run),
        cohorts=[ScoredCohortResponse.model_validate(c) for c in persisted_cohorts],
    )


@router.get("", response_model=list[AuditRunResponse])
def list_simulations(
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> list[AuditRunResponse]:
    """List recent causal uplift simulations belonging to the authenticated workspace."""
    rows = db.execute(
        select(AuditRun)
        .where(AuditRun.workspace_id == workspace.id, AuditRun.run_type == "uplift_simulation")
        .order_by(AuditRun.created_at.desc())
        .limit(50)
    ).scalars().all()
    return [AuditRunResponse.model_validate(r) for r in rows]


@router.get("/{run_id}", response_model=SimulationRunDetailResponse)
def get_simulation(
    run_id: str,
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> SimulationRunDetailResponse:
    """Fetch a persisted uplift simulation run alongside its scored cohorts."""
    run = db.execute(
        select(AuditRun).where(
            AuditRun.id == run_id,
            AuditRun.workspace_id == workspace.id,
            AuditRun.run_type == "uplift_simulation",
        )
    ).scalar_one_or_none()
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Simulation run not found.")
    cohorts = db.execute(
        select(ScoredCohort).where(ScoredCohort.audit_run_id == run.id)
    ).scalars().all()
    return SimulationRunDetailResponse(
        run=AuditRunResponse.model_validate(run),
        cohorts=[ScoredCohortResponse.model_validate(c) for c in cohorts],
    )
