"""Application configuration loaded from environment variables or .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for BehaviorOS Engine (SQLite local, PostgreSQL-ready)."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "BehaviorOS Engine API"
    app_version: str = "1.0.0"
    environment: str = "development"
    log_level: str = "INFO"

    database_url: str = f"sqlite:///{(REPO_ROOT / 'behavior_os.db').as_posix()}"
    default_workspace_name: str = "Acme Enterprise Demo"
    default_api_key: str = "bos-demo-key-2026"
    default_monthly_quota: int = 500

    cors_origins: str = "*"
    artifacts_dir: str = str(REPO_ROOT / "outputs")
    data_dir: str = str(REPO_ROOT / "data")

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        items = [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]
        return items or ["*"]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
