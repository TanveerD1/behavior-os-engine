"""Strict Pydantic v2 request and response schemas for BehaviorOS Engine."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Service liveness and version payload."""

    status: str = "ok"
    service: str
    version: str
    database_backend: str


class WorkspaceCreateRequest(BaseModel):
    """Payload to provision a new tenant workspace and API key."""

    name: str = Field(..., min_length=2, max_length=160)
    plan_tier: str = Field(default="growth", max_length=40)
    monthly_run_quota: int = Field(default=250, ge=1, le=100_000)


class WorkspaceResponse(BaseModel):
    """Safe workspace metadata (never returns raw API key)."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    slug: str
    api_key_prefix: str
    plan_tier: str
    monthly_run_quota: int
    runs_used: int
    is_active: bool
    created_at: datetime


class WorkspaceCreateResponse(BaseModel):
    """Response emitted once at workspace creation containing the plaintext key."""

    workspace: WorkspaceResponse
    api_key: str
    warning: str = "Store this API key securely. Only its SHA-256 hash is persisted."


class WorkspaceUsageResponse(BaseModel):
    """Aggregated workspace run counts and quota utilization."""

    workspace_id: str
    name: str
    plan_tier: str
    monthly_run_quota: int
    runs_used: int
    quota_remaining: int
    utilization_pct: float
    runs_by_type: dict[str, int]


class SurveyAuditRequest(BaseModel):
    """Request to run psychometric quality, EFA, 2PL IRT, and optional NLP extraction."""

    title: str = Field(default="Enterprise Survey Psychometric Audit", max_length=200)
    use_demo_data: bool = Field(
        default=True,
        description="If true and records are omitted, loads bundled synthetic enterprise survey/text data.",
    )
    records: list[dict[str, Any]] | None = Field(
        default=None,
        description="Inline respondent rows containing item columns, completion_seconds, and optional feedback_text.",
    )
    item_columns: list[str] | None = None
    reverse_items: list[str] | None = None
    construct_map: dict[str, list[str]] | None = None
    completion_time_col: str = "completion_seconds"
    speeder_threshold_seconds: float = Field(default=45.0, ge=5.0, le=600.0)
    scale_min: float = 1.0
    scale_max: float = 5.0
    run_irt: bool = True
    run_nlp: bool = True
    text_column: str = "feedback_text"
    n_topics: int = Field(default=5, ge=2, le=10)
    generate_pdf: bool = False


class AuditRunResponse(BaseModel):
    """Persisted audit or simulation run representation."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    workspace_id: str
    run_type: str
    status: str
    title: str
    input_rows: int
    summary_metrics: dict[str, Any]
    artifact_path: str | None = None
    created_at: datetime


class UpliftSimulationRequest(BaseModel):
    """Request to execute Kaplan-Meier survival, T-Learner uplift, and ROI optimization."""

    title: str = Field(default="Enterprise Retention Uplift Simulation", max_length=200)
    use_demo_data: bool = Field(
        default=True,
        description="If true and records are omitted, loads bundled synthetic enterprise cohort data.",
    )
    records: list[dict[str, Any]] | None = None
    feature_columns: list[str] | None = None
    treatment_col: str = "treatment"
    outcome_col: str = "retained"
    duration_col: str = "tenure_days"
    friction_col: str = "friction_cohort"
    intervention_cost_usd: float = Field(default=1.50, ge=0.0, le=500.0)
    retention_value_usd: float = Field(default=25.00, gt=0.0, le=10_000.0)
    test_size: float = Field(default=0.30, ge=0.15, le=0.50)
    generate_pdf: bool = False


class ScoredCohortResponse(BaseModel):
    """Segment-level summary persisted for an uplift simulation run."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    segment_name: str
    user_count: int
    share_pct: float
    mean_uplift: float
    expected_incremental_saves: float
    recommended_action: str


class SimulationRunDetailResponse(BaseModel):
    """Full uplift simulation record including persisted scored cohorts."""

    run: AuditRunResponse
    cohorts: list[ScoredCohortResponse]
