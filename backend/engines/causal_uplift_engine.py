"""Kaplan-Meier survival analysis, LightGBM T-Learner uplift, and budget ROI optimizer."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


@dataclass
class CausalUpliftResult:
    """Structured output of survival modeling, T-Learner uplift, and ROI optimization."""

    summary: dict[str, Any]
    cohort_table: pd.DataFrame
    roi_sweep: pd.DataFrame
    qini_curve: pd.DataFrame
    survival_curves: dict[str, dict[str, list[float]]]
    holdout_df: pd.DataFrame


def compute_qini_curve(y_true: np.ndarray, treatment: np.ndarray, uplift_pred: np.ndarray) -> tuple[pd.DataFrame, float, float]:
    """Compute cumulative Qini curve, Qini coefficient, and AUUC on a holdout cohort."""
    order = np.argsort(-uplift_pred)
    y_s = np.asarray(y_true, dtype=float)[order]
    t_s = np.asarray(treatment, dtype=float)[order]

    cum_t = np.cumsum(t_s)
    cum_c = np.cumsum(1.0 - t_s)
    cum_yt = np.cumsum(y_s * t_s)
    cum_yc = np.cumsum(y_s * (1.0 - t_s))

    # Incremental outcomes scaled to treated count (standard Qini formulation)
    ratio = np.divide(cum_t, cum_c, out=np.zeros_like(cum_t), where=cum_c > 0)
    qini_y = cum_yt - cum_yc * ratio

    n_total = len(y_s)
    total_t = float(cum_t[-1])
    total_c = float(cum_c[-1])
    total_lift = float(cum_yt[-1] - cum_yc[-1] * (total_t / max(total_c, 1.0)))

    frac = np.arange(1, n_total + 1) / float(n_total)
    random_qini = total_lift * frac

    # AUUC & Qini coefficient (area between model curve and random baseline)
    qini_coef = float(np.trapezoid(qini_y - random_qini, frac))
    auuc = float(np.trapezoid(qini_y / max(n_total, 1.0), frac))

    # Downsample curve cleanly to ~101 points for plotting & JSON transport
    idx = np.unique(np.linspace(0, n_total - 1, min(101, n_total), dtype=int))
    curve_df = pd.DataFrame(
        {
            "fraction_targeted": np.round(frac[idx], 4),
            "qini_incremental_saves": np.round(qini_y[idx], 3),
            "random_baseline": np.round(random_qini[idx], 3),
        }
    )
    return curve_df, qini_coef, auuc


def _assign_quadrant(uplift: float, p_control: float, breakeven: float) -> str:
    """Segment users into standard causal uplift quadrants."""
    if uplift >= breakeven:
        return "Persuadables"
    if uplift <= -0.02:
        return "Sleeping Dogs"
    if p_control >= 0.55:
        return "Sure Things"
    return "Lost Causes"


def run_causal_uplift_simulation(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    treatment_col: str = "treatment",
    outcome_col: str = "retained",
    duration_col: str = "tenure_days",
    friction_col: str = "friction_cohort",
    intervention_cost_usd: float = 1.50,
    retention_value_usd: float = 25.00,
    test_size: float = 0.30,
    random_state: int = 42,
) -> CausalUpliftResult:
    """Run Kaplan-Meier survival curves, LightGBM T-Learner uplift, and net ROI optimization.

    Args:
        df: Account-level experimental dataset containing treatment, outcome, and covariates.
        feature_columns: Numeric predictor columns (excludes treatment, outcome, true CATE).
        treatment_col: Binary treatment indicator column (0/1).
        outcome_col: Binary retention indicator column (0/1).
        duration_col: Tenure / time-to-event duration column in days.
        friction_col: Optional cohort label column for stratified Kaplan-Meier curves.
        intervention_cost_usd: Unit cost per targeted user.
        retention_value_usd: Gross value per retained user saved.
        test_size: Holdout fraction for unbiased Qini and ROI evaluation.
        random_state: Deterministic random seed.

    Returns:
        CausalUpliftResult with metrics, cohort summary, ROI sweep, Qini curve, and KM curves.
    """
    required = {treatment_col, outcome_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for uplift simulation: {sorted(missing)}")
    if len(df) < 100:
        raise ValueError("At least 100 rows are required for uplift modeling.")

    work = df.copy()
    work[treatment_col] = pd.to_numeric(work[treatment_col], errors="coerce").fillna(0).astype(int)
    work[outcome_col] = pd.to_numeric(work[outcome_col], errors="coerce").fillna(0).astype(int)

    if feature_columns is None:
        excluded = {
            treatment_col, outcome_col, duration_col, friction_col,
            "user_id", "account_id", "id", "true_cate", "baseline_prob", "churned",
        }
        feature_columns = [
            c for c in work.columns if c not in excluded and pd.api.types.is_numeric_dtype(work[c])
        ]
    if not feature_columns:
        raise ValueError("No numeric feature columns available for uplift modeling.")

    x_all = work[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    t_all = work[treatment_col].to_numpy(dtype=int)
    y_all = work[outcome_col].to_numpy(dtype=int)

    # Stratified split on (treatment, outcome)
    strata = t_all * 2 + y_all
    idx_train, idx_test = train_test_split(
        np.arange(len(work)),
        test_size=test_size,
        stratify=strata,
        random_state=random_state,
    )

    x_tr, x_te = x_all.iloc[idx_train], x_all.iloc[idx_test]
    t_tr, t_te = t_all[idx_train], t_all[idx_test]
    y_tr, y_te = y_all[idx_train], y_all[idx_test]

    lgb_params: dict[str, Any] = {
        "n_estimators": 140,
        "learning_rate": 0.05,
        "num_leaves": 23,
        "min_child_samples": 25,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "random_state": random_state,
        "n_jobs": 1,
        "verbose": -1,
    }
    m_treated = LGBMClassifier(**lgb_params)
    m_control = LGBMClassifier(**lgb_params)
    m_treated.fit(x_tr.loc[t_tr == 1], y_tr[t_tr == 1])
    m_control.fit(x_tr.loc[t_tr == 0], y_tr[t_tr == 0])

    p1 = m_treated.predict_proba(x_te)[:, 1]
    p0 = m_control.predict_proba(x_te)[:, 1]
    uplift = p1 - p0

    qini_df, qini_coef, auuc = compute_qini_curve(y_te, t_te, uplift)

    # Empirical Net Policy ROI sweep on holdout
    breakeven_lift = intervention_cost_usd / retention_value_usd
    order = np.argsort(-uplift)
    y_s, t_s = y_te[order].astype(float), t_te[order].astype(float)
    n_test = len(y_te)

    sweep_rows: list[dict[str, Any]] = []
    for pct in range(5, 101, 5):
        k = max(1, int(round(n_test * pct / 100.0)))
        sub_y, sub_t = y_s[:k], t_s[:k]
        n_t = float((sub_t == 1).sum())
        n_c = float((sub_t == 0).sum())
        rate_t = float(sub_y[sub_t == 1].mean()) if n_t > 0 else 0.0
        rate_c = float(sub_y[sub_t == 0].mean()) if n_c > 0 else 0.0
        inc_rate = rate_t - rate_c
        inc_saves = inc_rate * k
        cost = intervention_cost_usd * k
        net_profit = retention_value_usd * inc_saves - cost
        sweep_rows.append(
            {
                "pct_targeted": pct,
                "users_targeted": k,
                "empirical_lift": round(inc_rate, 4),
                "incremental_saves": round(inc_saves, 2),
                "campaign_cost_usd": round(cost, 2),
                "net_profit_usd": round(net_profit, 2),
                "roi_pct": round((net_profit / cost * 100.0) if cost > 0 else 0.0, 2),
            }
        )
    roi_sweep = pd.DataFrame(sweep_rows)
    best_row = roi_sweep.loc[roi_sweep["net_profit_usd"].idxmax()]
    treat_all_row = roi_sweep.loc[roi_sweep["pct_targeted"] == 100].iloc[0]

    # Cohort segmentation table
    quadrants = [_assign_quadrant(float(u), float(c0), breakeven_lift) for u, c0 in zip(uplift, p0)]
    holdout_df = work.iloc[idx_test].copy().reset_index(drop=True)
    holdout_df["p_retain_treated"] = np.round(p1, 4)
    holdout_df["p_retain_control"] = np.round(p0, 4)
    holdout_df["predicted_uplift"] = np.round(uplift, 4)
    holdout_df["segment"] = quadrants

    action_map = {
        "Persuadables": "Target with retention nudge (positive net ROI)",
        "Sure Things": "Suppress nudge; preserve margin",
        "Lost Causes": "Suppress nudge; route to low-cost win-back later",
        "Sleeping Dogs": "Exclude strictly; nudges reduce retention",
    }
    cohort_rows: list[dict[str, Any]] = []
    for seg in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        sub = holdout_df[holdout_df["segment"] == seg]
        if sub.empty:
            continue
        cnt = int(len(sub))
        mean_u = float(sub["predicted_uplift"].mean())
        cohort_rows.append(
            {
                "segment_name": seg,
                "user_count": cnt,
                "share_pct": round(cnt / n_test * 100.0, 2),
                "mean_uplift": round(mean_u, 4),
                "expected_incremental_saves": round(mean_u * cnt, 2),
                "recommended_action": action_map[seg],
            }
        )
    cohort_table = pd.DataFrame(cohort_rows)

    # Kaplan-Meier survival curves (optional duration & friction cohort)
    survival_curves: dict[str, dict[str, list[float]]] = {}
    km_summary: dict[str, Any] = {}
    if duration_col in work.columns:
        durations = pd.to_numeric(work[duration_col], errors="coerce").fillna(1.0).clip(lower=1.0)
        events = (1 - y_all).astype(int)  # event = churned
        if friction_col in work.columns:
            groups = sorted(work[friction_col].astype(str).unique().tolist())
            for g in groups:
                m = work[friction_col].astype(str) == g
                kmf = KaplanMeierFitter()
                kmf.fit(durations[m], event_observed=events[m], label=g)
                tl = kmf.survival_function_.index.to_numpy(dtype=float)
                sf = kmf.survival_function_[g].to_numpy(dtype=float)
                step_idx = np.unique(np.linspace(0, len(tl) - 1, min(60, len(tl)), dtype=int))
                survival_curves[g] = {
                    "days": [round(float(x), 1) for x in tl[step_idx]],
                    "survival": [round(float(x), 4) for x in sf[step_idx]],
                }
                d90 = float(kmf.predict(90))
                d180 = float(kmf.predict(180))
                km_summary[g] = {"day_90_survival": round(d90, 4), "day_180_survival": round(d180, 4)}
            if len(groups) >= 2:
                m_low = work[friction_col].astype(str) == groups[0]
                m_high = work[friction_col].astype(str) == groups[-1]
                lr = logrank_test(durations[m_low], durations[m_high], events[m_low], events[m_high])
                km_summary["logrank_p_value"] = float(lr.p_value)
        else:
            kmf = KaplanMeierFitter()
            kmf.fit(durations, event_observed=events, label="Overall")
            tl = kmf.survival_function_.index.to_numpy(dtype=float)
            sf = kmf.survival_function_["Overall"].to_numpy(dtype=float)
            survival_curves["Overall"] = {
                "days": [round(float(x), 1) for x in tl],
                "survival": [round(float(x), 4) for x in sf],
            }

    summary = {
        "total_users": int(len(work)),
        "holdout_users": int(n_test),
        "baseline_retention_pct": round(float(y_all.mean() * 100.0), 2),
        "treatment_rate_pct": round(float(t_all.mean() * 100.0), 2),
        "unit_cost_usd": float(intervention_cost_usd),
        "retention_value_usd": float(retention_value_usd),
        "breakeven_lift": round(float(breakeven_lift), 4),
        "qini_coefficient": round(qini_coef, 3),
        "auuc": round(auuc, 5),
        "optimal_targeting_pct": int(best_row["pct_targeted"]),
        "optimal_net_profit_usd": round(float(best_row["net_profit_usd"]), 2),
        "optimal_roi_pct": round(float(best_row["roi_pct"]), 2),
        "treat_all_net_profit_usd": round(float(treat_all_row["net_profit_usd"]), 2),
        "profit_gain_vs_treat_all_usd": round(
            float(best_row["net_profit_usd"] - treat_all_row["net_profit_usd"]), 2
        ),
        "survival_summary": km_summary,
        "cohorts": cohort_rows,
    }
    logger.info(
        "causal_uplift_complete n=%d qini=%.2f optimal_pct=%d profit=$%.2f",
        len(work),
        qini_coef,
        summary["optimal_targeting_pct"],
        summary["optimal_net_profit_usd"],
    )
    return CausalUpliftResult(
        summary=summary,
        cohort_table=cohort_table,
        roi_sweep=roi_sweep,
        qini_curve=qini_df,
        survival_curves=survival_curves,
        holdout_df=holdout_df,
    )
