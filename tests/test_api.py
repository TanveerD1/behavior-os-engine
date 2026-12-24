"""FastAPI TestClient integration tests covering auth, DB persistence, and endpoints."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.database import Base, get_db, seed_default_workspace
from backend.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Yield a TestClient backed by an isolated temporary SQLite database."""
    db_path = tmp_path / "test_behavior_os.db"
    test_engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    Base.metadata.create_all(bind=test_engine)

    with TestingSession() as session:
        seed_default_workspace(session)

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app = create_app()
    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as tc:
        yield tc


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"


def test_auth_rejects_missing_and_invalid_key(client: TestClient) -> None:
    assert client.get("/v1/workspaces/me").status_code == 401
    assert client.get("/v1/workspaces/me", headers={"X-API-Key": "wrong-key"}).status_code == 401


def test_workspace_create_and_usage_metering(client: TestClient) -> None:
    create_resp = client.post(
        "/v1/workspaces",
        json={"name": "Pilot Health Org", "plan_tier": "growth", "monthly_run_quota": 50},
    )
    assert create_resp.status_code == 201
    payload = create_resp.json()
    api_key = payload["api_key"]
    ws_id = payload["workspace"]["id"]
    assert api_key.startswith("bos_live_")

    me_resp = client.get("/v1/workspaces/me", headers={"X-API-Key": api_key})
    assert me_resp.status_code == 200
    assert me_resp.json()["id"] == ws_id

    # Inline survey audit (lightweight synthetic payload)
    rng = np.random.default_rng(42)
    records = []
    for i in range(60):
        val = float(np.clip(np.rint(rng.normal(3.5, 0.9)), 1, 5))
        records.append({
            "respondent_id": f"R{i}",
            "completion_seconds": 15.0 if i < 5 else 180.0,
            "I1": val, "I2": val, "I3": float(np.clip(val + rng.choice([-1, 0, 1]), 1, 5)),
            "I4": 6.0 - val, "I5": val, "I6": float(np.clip(val, 1, 5)),
            "feedback_text": "Hidden fee pricing was confusing and slow support delay" if i % 2 == 0 else "Love great clear fast dashboard value",
        })

    audit_resp = client.post(
        "/v1/audits/survey",
        headers={"X-API-Key": api_key},
        json={
            "title": "Integration Survey Audit",
            "use_demo_data": False,
            "records": records,
            "item_columns": ["I1", "I2", "I3", "I4", "I5", "I6"],
            "reverse_items": ["I4"],
            "run_irt": False,
            "run_nlp": True,
            "n_topics": 3,
        },
    )
    assert audit_resp.status_code == 201
    audit_id = audit_resp.json()["id"]
    assert audit_resp.json()["summary_metrics"]["psychometrics"]["flag_breakdown"]["speeder"] == 5

    fetch_audit = client.get(f"/v1/audits/{audit_id}", headers={"X-API-Key": api_key})
    assert fetch_audit.status_code == 200
    assert fetch_audit.json()["id"] == audit_id

    # Inline uplift simulation
    sim_records = []
    for i in range(180):
        e = float(rng.uniform(0, 1))
        t = int(rng.binomial(1, 0.5))
        y = int(rng.binomial(1, np.clip(0.25 + 0.4 * e + 0.2 * t * (0.3 < e < 0.7), 0.05, 0.95)))
        sim_records.append({
            "engagement": e,
            "steps": int(1 + 5 * e),
            "treatment": t,
            "retained": y,
            "tenure_days": 180.0 if y == 1 else float(rng.uniform(10, 140)),
            "friction_cohort": "High Friction" if e < 0.4 else "Low Friction",
        })

    sim_resp = client.post(
        "/v1/simulations/uplift",
        headers={"X-API-Key": api_key},
        json={"title": "Integration Uplift Sim", "use_demo_data": False, "records": sim_records},
    )
    assert sim_resp.status_code == 201
    sim_data = sim_resp.json()
    sim_id = sim_data["run"]["id"]
    assert len(sim_data["cohorts"]) >= 1

    get_sim = client.get(f"/v1/simulations/{sim_id}", headers={"X-API-Key": api_key})
    assert get_sim.status_code == 200

    usage = client.get(f"/v1/workspaces/{ws_id}/usage", headers={"X-API-Key": api_key})
    assert usage.status_code == 200
    assert usage.json()["runs_used"] == 2
    assert usage.json()["runs_by_type"]["survey_audit"] == 1
    assert usage.json()["runs_by_type"]["uplift_simulation"] == 1

    # 404 check
    assert client.get("/v1/audits/nonexistent-id", headers={"X-API-Key": api_key}).status_code == 404
