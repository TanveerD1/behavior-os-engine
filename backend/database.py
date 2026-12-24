"""SQLAlchemy 2.x ORM models and database session management."""

from __future__ import annotations

import hashlib
import secrets
import uuid
from collections.abc import Generator
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from backend.config import get_settings


def _utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def hash_api_key(raw_key: str) -> str:
    """Hash API keys with SHA-256 before storing or querying in the database."""
    return hashlib.sha256(raw_key.strip().encode("utf-8")).hexdigest()


def generate_api_key(prefix: str = "bos_live_") -> str:
    """Generate a cryptographically random workspace API key."""
    return f"{prefix}{secrets.token_urlsafe(24)}"


class Base(DeclarativeBase):
    """Declarative base for BehaviorOS ORM tables."""


class Workspace(Base):
    """Multi-tenant workspace with API-key authentication and usage metering."""

    __tablename__ = "workspaces"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    slug: Mapped[str] = mapped_column(String(160), unique=True, nullable=False, index=True)
    api_key_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    api_key_prefix: Mapped[str] = mapped_column(String(24), nullable=False)
    plan_tier: Mapped[str] = mapped_column(String(40), nullable=False, default="enterprise_pilot")
    monthly_run_quota: Mapped[int] = mapped_column(Integer, nullable=False, default=500)
    runs_used: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_active: Mapped[bool] = mapped_column(default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    audit_runs: Mapped[list["AuditRun"]] = relationship(
        back_populates="workspace", cascade="all, delete-orphan"
    )
    scored_cohorts: Mapped[list["ScoredCohort"]] = relationship(
        back_populates="workspace", cascade="all, delete-orphan"
    )


class AuditRun(Base):
    """Persisted record of a psychometric audit or causal uplift simulation."""

    __tablename__ = "audit_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    workspace_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False, index=True
    )
    run_type: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    title: Mapped[str] = mapped_column(String(200), nullable=False, default="Diagnostic Run")
    input_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    summary_metrics: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    artifact_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    workspace: Mapped[Workspace] = relationship(back_populates="audit_runs")
    scored_cohorts: Mapped[list["ScoredCohort"]] = relationship(
        back_populates="audit_run", cascade="all, delete-orphan"
    )


class ScoredCohort(Base):
    """Segment-level scored cohort output from uplift or survival simulations."""

    __tablename__ = "scored_cohorts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    workspace_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False, index=True
    )
    audit_run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("audit_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    segment_name: Mapped[str] = mapped_column(String(80), nullable=False)
    user_count: Mapped[int] = mapped_column(Integer, nullable=False)
    share_pct: Mapped[float] = mapped_column(Float, nullable=False)
    mean_uplift: Mapped[float] = mapped_column(Float, nullable=False)
    expected_incremental_saves: Mapped[float] = mapped_column(Float, nullable=False)
    recommended_action: Mapped[str] = mapped_column(String(180), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    workspace: Mapped[Workspace] = relationship(back_populates="scored_cohorts")
    audit_run: Mapped[AuditRun] = relationship(back_populates="scored_cohorts")


def build_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine compatible with SQLite and PostgreSQL."""
    url = database_url or get_settings().database_url
    connect_args: dict[str, Any] = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(url, connect_args=connect_args, future=True, pool_pre_ping=True)


engine = build_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(target_engine: Engine | None = None) -> None:
    """Create database tables if they do not exist."""
    Base.metadata.create_all(bind=target_engine or engine)


def seed_default_workspace(session: Session) -> Workspace:
    """Ensure the default demo workspace exists without hardcoding any API key.

    If ``DEFAULT_API_KEY`` is explicitly supplied via environment variables or ``.env``,
    its SHA-256 hash is stored; otherwise a cryptographically random key is generated.
    """
    settings = get_settings()
    existing = session.execute(
        select(Workspace).where(Workspace.slug == "acme-enterprise-demo")
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    raw_key = settings.default_api_key.strip() or generate_api_key()
    ws = Workspace(
        name=settings.default_workspace_name,
        slug="acme-enterprise-demo",
        api_key_hash=hash_api_key(raw_key),
        api_key_prefix=f"{raw_key[:8]}...",
        plan_tier="enterprise_pilot",
        monthly_run_quota=settings.default_monthly_quota,
        runs_used=0,
        is_active=True,
    )
    session.add(ws)
    session.commit()
    session.refresh(ws)
    return ws


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
