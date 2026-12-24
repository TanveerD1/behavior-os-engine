"""FastAPI application entrypoint for BehaviorOS Engine."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import get_settings
from backend.database import SessionLocal, init_db, seed_default_workspace
from backend.routers import audits, simulations, workspaces
from backend.schemas import HealthResponse


def _configure_logging(level: str) -> None:
    """Configure structured key-value logging for API workers."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s level=%(levelname)s logger=%(name)s msg=%(message)s",
    )


def create_app() -> FastAPI:
    """Application factory enabling clean isolated TestClient instantiation."""
    settings = get_settings()
    _configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        init_db()
        with SessionLocal() as session:
            seed_default_workspace(session)
        logging.getLogger(__name__).info("behavior_os_started version=%s", settings.app_version)
        yield

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Full-stack behavioral intelligence API providing psychometric sanitization, "
            "2PL IRT calibration, TF-IDF/NMF qualitative friction extraction, Kaplan-Meier "
            "survival analysis, LightGBM T-Learner uplift ROI optimization, and boardroom PDF memos."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        backend = "sqlite" if settings.database_url.startswith("sqlite") else "postgresql"
        return HealthResponse(
            status="ok",
            service=settings.app_name,
            version=settings.app_version,
            database_backend=backend,
        )

    application.include_router(workspaces.router)
    application.include_router(audits.router)
    application.include_router(simulations.router)
    return application


app = create_app()
