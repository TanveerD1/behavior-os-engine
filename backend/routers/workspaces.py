"""Workspace provisioning, API-key authentication, and usage metering routes."""

from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException, Header, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.database import AuditRun, Workspace, generate_api_key, get_db, hash_api_key
from backend.schemas import (
    WorkspaceCreateRequest,
    WorkspaceCreateResponse,
    WorkspaceResponse,
    WorkspaceUsageResponse,
)

router = APIRouter(prefix="/v1/workspaces", tags=["Workspaces & Auth"])


def require_workspace(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
) -> Workspace:
    """Validate the caller's X-API-Key header and return the matching active workspace."""
    if not x_api_key or not x_api_key.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header.",
        )
    key_hash = hash_api_key(x_api_key)
    ws = db.execute(
        select(Workspace).where(Workspace.api_key_hash == key_hash, Workspace.is_active.is_(True))
    ).scalar_one_or_none()
    if ws is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or inactive API key.",
        )
    return ws


def _slugify(name: str, db: Session) -> str:
    """Generate a unique URL-safe slug from workspace name."""
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "workspace"
    candidate = base
    suffix = 1
    while db.execute(select(Workspace.id).where(Workspace.slug == candidate)).first() is not None:
        suffix += 1
        candidate = f"{base}-{suffix}"
    return candidate


@router.post("", response_model=WorkspaceCreateResponse, status_code=status.HTTP_201_CREATED)
def create_workspace(
    payload: WorkspaceCreateRequest,
    db: Session = Depends(get_db),
) -> WorkspaceCreateResponse:
    """Provision a new tenant workspace and return its plaintext API key once."""
    raw_key = generate_api_key()
    ws = Workspace(
        name=payload.name.strip(),
        slug=_slugify(payload.name, db),
        api_key_hash=hash_api_key(raw_key),
        api_key_prefix=f"{raw_key[:12]}...",
        plan_tier=payload.plan_tier,
        monthly_run_quota=payload.monthly_run_quota,
        runs_used=0,
        is_active=True,
    )
    db.add(ws)
    db.commit()
    db.refresh(ws)
    return WorkspaceCreateResponse(
        workspace=WorkspaceResponse.model_validate(ws),
        api_key=raw_key,
    )


@router.get("/me", response_model=WorkspaceResponse)
def get_current_workspace(
    workspace: Workspace = Depends(require_workspace),
) -> WorkspaceResponse:
    """Return metadata for the workspace authenticated via X-API-Key."""
    return WorkspaceResponse.model_validate(workspace)


@router.get("/{workspace_id}/usage", response_model=WorkspaceUsageResponse)
def get_workspace_usage(
    workspace_id: str,
    workspace: Workspace = Depends(require_workspace),
    db: Session = Depends(get_db),
) -> WorkspaceUsageResponse:
    """Return usage metering and run breakdown for the caller's workspace."""
    if workspace.id != workspace_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="API key does not have access to this workspace.",
        )
    grouped = db.execute(
        select(AuditRun.run_type, func.count(AuditRun.id))
        .where(AuditRun.workspace_id == workspace.id)
        .group_by(AuditRun.run_type)
    ).all()
    runs_by_type = {str(rt): int(cnt) for rt, cnt in grouped}
    remaining = max(0, workspace.monthly_run_quota - workspace.runs_used)
    util = round(
        (workspace.runs_used / workspace.monthly_run_quota * 100.0) if workspace.monthly_run_quota > 0 else 0.0,
        2,
    )
    return WorkspaceUsageResponse(
        workspace_id=workspace.id,
        name=workspace.name,
        plan_tier=workspace.plan_tier,
        monthly_run_quota=workspace.monthly_run_quota,
        runs_used=workspace.runs_used,
        quota_remaining=remaining,
        utilization_pct=util,
        runs_by_type=runs_by_type,
    )
