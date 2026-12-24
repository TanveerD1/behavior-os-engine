"""Unit tests for Qini math, causal T-Learner uplift, and ROI optimization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.engines.causal_uplift_engine import compute_qini_curve, run_causal_uplift_simulation


def _synthetic_rct(n: int = 1200, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    eng = rng.uniform(0, 1, n)
    treatment = rng.binomial(1, 0.5, n)
    base_p = 0.25 + 0.45 * eng
    true_cate = 0.30 * np.exp(-((eng - 0.5) / 0.18) ** 2) - 0.08 * (eng > 0.82)
    retained = rng.binomial(1, np.clip(base_p + treatment * true_cate, 0.02, 0.98))
    friction = np.where(eng < 0.35, "High Friction", "Low Friction")
    tenure = np.where(retained == 1, 180.0, rng.uniform(10, 140, n))
    return pd.DataFrame({
        "engagement_score": eng,
        "activity_days": rng.poisson(1 + 5 * eng),
        "treatment": treatment,
        "retained": retained,
        "friction_cohort": friction,
        "tenure_days": tenure,
    })


def test_qini_curve_beats_random_for_oracle_ranking() -> None:
    rng = np.random.default_rng(11)
    n = 1000
    true_lift = np.linspace(-0.2, 0.4, n)
    t = rng.binomial(1, 0.5, n)
    p = np.clip(0.35 + t * true_lift, 0.05, 0.95)
    y = rng.binomial(1, p)

    curve, qini_coef, auuc = compute_qini_curve(y, t, true_lift)
    assert len(curve) > 10
    assert qini_coef > 0.0
    assert auuc > 0.0


def test_uplift_simulation_recovers_survival_and_roi() -> None:
    df = _synthetic_rct()
    res = run_causal_uplift_simulation(df, intervention_cost_usd=1.50, retention_value_usd=25.00)

    km = res.summary["survival_summary"]
    assert km["Low Friction"]["day_90_survival"] > km["High Friction"]["day_90_survival"]
    assert res.summary["optimal_net_profit_usd"] >= res.summary["treat_all_net_profit_usd"]
    assert not res.cohort_table.empty
    assert not res.roi_sweep.empty
    assert int(res.roi_sweep["users_targeted"].max()) == res.summary["holdout_users"]


def test_uplift_simulation_requires_columns() -> None:
    with pytest.raises(ValueError, match="Missing required columns"):
        run_causal_uplift_simulation(pd.DataFrame({"x": [1, 2, 3]}))
