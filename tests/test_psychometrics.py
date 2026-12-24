"""Unit tests for the psychometric sanitization, EFA, and 2PL IRT engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.engines.psychometric_engine import fit_2pl_irt_mml, run_psychometric_audit


def _build_synthetic_survey(seed: int = 123) -> tuple[pd.DataFrame, list[str], list[str], dict[str, list[str]]]:
    rng = np.random.default_rng(seed)
    n = 400
    construct_map = {
        "Trust": ["T1", "T2", "T3", "T4_R"],
        "Utility": ["U1", "U2", "U3", "U4_R"],
    }
    items = [c for cols in construct_map.values() for c in cols]
    revs = ["T4_R", "U4_R"]
    f1 = rng.normal(0, 1, n)
    f2 = rng.normal(0, 1, n)

    data: dict[str, object] = {
        "respondent_id": [f"R{i:03d}" for i in range(n)],
        "completion_seconds": np.clip(rng.normal(200, 40, n), 70, 400),
    }
    for col, lam in zip(construct_map["Trust"], [0.9, 0.85, 0.8, -0.82]):
        data[col] = np.clip(np.rint(3.0 + lam * f1 + rng.normal(0, 0.45, n)), 1, 5)
    for col, lam in zip(construct_map["Utility"], [0.9, 0.85, 0.8, -0.82]):
        data[col] = np.clip(np.rint(3.0 + lam * f2 + rng.normal(0, 0.45, n)), 1, 5)

    df = pd.DataFrame(data)
    # Inject 20 speeders and 20 straight-liners
    df.loc[:19, "completion_seconds"] = 20.0
    for c in items:
        df.loc[:19, c] = rng.integers(1, 6, size=20)
        df.loc[20:39, c] = 3.0
    return df, items, revs, construct_map


def test_psychometric_audit_removes_anomalies_and_lifts_alpha() -> None:
    df, items, revs, cmap = _build_synthetic_survey()
    res = run_psychometric_audit(df, item_columns=items, reverse_items=revs, construct_map=cmap, run_irt=False)

    assert res.summary["removed_respondents"] >= 40
    assert res.summary["flag_breakdown"]["speeder"] == 20
    assert res.summary["flag_breakdown"]["straight_liner"] >= 20
    # Confirm every injected straight-liner (rows 20..39) was caught
    assert (res.anomaly_log.loc[20:39, "flag"] == "straight_liner").all()
    assert res.summary["mean_clean_alpha"] > res.summary["mean_raw_alpha"]
    assert res.summary["mean_clean_alpha"] >= 0.75
    assert res.summary["efa"]["kmo"] >= 0.65


def test_2pl_irt_parameter_recovery() -> None:
    rng = np.random.default_rng(7)
    n_resp, n_items = 900, 14
    theta = rng.normal(0, 1, size=n_resp)
    a_true = np.linspace(0.8, 2.0, n_items)
    b_true = np.linspace(-1.8, 1.8, n_items)
    probs = 1.0 / (1.0 + np.exp(-a_true[None, :] * (theta[:, None] - b_true[None, :])))
    y = rng.binomial(1, probs).astype(float)

    items_df, eap_theta, info = fit_2pl_irt_mml(y, [f"I{i}" for i in range(n_items)], n_quad=21, max_iter=25)
    assert np.corrcoef(items_df["difficulty_b"], b_true)[0, 1] > 0.95
    assert np.corrcoef(eap_theta, theta)[0, 1] > 0.85
    assert info["iterations"] >= 1


def test_psychometric_audit_rejects_empty_df() -> None:
    with pytest.raises(ValueError, match="empty"):
        run_psychometric_audit(pd.DataFrame())
