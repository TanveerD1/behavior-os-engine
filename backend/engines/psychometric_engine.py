"""Psychometric quality auditing, EFA, and 2PL IRT MML-EM engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import chi2

logger = logging.getLogger(__name__)


@dataclass
class PsychometricAuditResult:
    """Structured output of the psychometric sanitization, EFA, and IRT pipeline."""

    summary: dict[str, Any]
    cleaned_df: pd.DataFrame
    anomaly_log: pd.DataFrame
    reliability_table: pd.DataFrame
    factor_loadings: pd.DataFrame
    eigenvalues: list[float]
    irt_parameters: pd.DataFrame | None = None
    theta_estimates: np.ndarray | None = None


def _cronbach_alpha(matrix: np.ndarray) -> float:
    """Compute Cronbach's alpha on a respondents-by-items numeric array."""
    clean = matrix[~np.isnan(matrix).any(axis=1)]
    if clean.shape[0] < 3 or clean.shape[1] < 2:
        return 0.0
    item_vars = clean.var(axis=0, ddof=1)
    total_var = clean.sum(axis=1).var(ddof=1)
    if total_var <= 1e-12:
        return 0.0
    k = clean.shape[1]
    alpha = (k / (k - 1.0)) * (1.0 - item_vars.sum() / total_var)
    return float(np.clip(alpha, -1.0, 1.0))


def _kmo_score(corr: np.ndarray) -> float:
    """Compute the Kaiser-Meyer-Olkin (KMO) measure of sampling adequacy."""
    p = corr.shape[0]
    if p < 2:
        return 0.0
    reg_corr = corr + np.eye(p) * 1e-6
    try:
        inv_corr = np.linalg.inv(reg_corr)
    except np.linalg.LinAlgError:
        inv_corr = np.linalg.pinv(reg_corr)
    diag = np.sqrt(np.clip(np.diag(inv_corr), 1e-12, None))
    partial = -inv_corr / np.outer(diag, diag)
    np.fill_diagonal(partial, 0.0)
    r_off = corr.copy()
    np.fill_diagonal(r_off, 0.0)
    r_sq = float((r_off**2).sum())
    p_sq = float((partial**2).sum())
    if (r_sq + p_sq) <= 1e-12:
        return 0.0
    return float(np.clip(r_sq / (r_sq + p_sq), 0.0, 1.0))


def _bartlett_test(corr: np.ndarray, n_obs: int) -> tuple[float, float]:
    """Compute Bartlett's test of sphericity (chi-square statistic, p-value)."""
    p = corr.shape[0]
    if n_obs <= p + 2 or p < 2:
        return 0.0, 1.0
    sign, logdet = np.linalg.slogdet(corr + np.eye(p) * 1e-6)
    if sign <= 0:
        return 0.0, 1.0
    stat = float(-((n_obs - 1.0) - (2.0 * p + 5.0) / 6.0) * logdet)
    df = p * (p - 1) // 2
    p_val = float(chi2.sf(max(stat, 0.0), df))
    return max(stat, 0.0), p_val


def _varimax(loadings: np.ndarray, gamma: float = 1.0, max_iter: int = 100, tol: float = 1e-6) -> np.ndarray:
    """Apply orthogonal Varimax rotation to an unrotated factor loading matrix."""
    p, k = loadings.shape
    if k < 2:
        return loadings.copy()
    rotation = np.eye(k)
    d = 0.0
    for _ in range(max_iter):
        d_old = d
        lam = loadings @ rotation
        col_sums = (lam**2).sum(axis=0)
        u = loadings.T @ (lam**3 - (gamma / p) * lam * col_sums)
        s_left, singular, s_right = np.linalg.svd(u)
        rotation = s_left @ s_right
        d = float(singular.sum())
        if d_old > 0 and abs(d - d_old) < tol:
            break
    return loadings @ rotation


def _principal_axis_efa(df_items: pd.DataFrame, n_factors: int) -> tuple[pd.DataFrame, list[float], float, float, float]:
    """Run CPU-only principal-axis factoring with Kaiser-Varimax rotation."""
    clean = df_items.dropna()
    n_obs, p = clean.shape
    corr = np.corrcoef(clean.to_numpy(dtype=float), rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)

    kmo = _kmo_score(corr)
    bartlett_stat, bartlett_p = _bartlett_test(corr, n_obs)

    eigvals, _ = np.linalg.eigh(corr)
    eigvals = np.sort(eigvals)[::-1]

    k = int(max(1, min(n_factors, p - 1)))
    # Initialize communalities via squared multiple correlations (bounded)
    inv_corr = np.linalg.pinv(corr + np.eye(p) * 1e-6)
    h2 = np.clip(1.0 - 1.0 / np.clip(np.diag(inv_corr), 1e-6, None), 0.1, 0.95)
    reduced = corr.copy()
    for _ in range(25):
        np.fill_diagonal(reduced, h2)
        vals, vecs = np.linalg.eigh(reduced)
        order = np.argsort(vals)[::-1]
        vals = np.clip(vals[order][:k], 0.0, None)
        vecs = vecs[:, order][:, :k]
        lam = vecs * np.sqrt(vals)
        new_h2 = np.clip((lam**2).sum(axis=1), 0.05, 0.99)
        if np.max(np.abs(new_h2 - h2)) < 1e-4:
            h2 = new_h2
            break
        h2 = new_h2

    # Kaiser normalization before Varimax
    norms = np.sqrt(np.clip((lam**2).sum(axis=1, keepdims=True), 1e-8, None))
    rotated = _varimax(lam / norms) * norms

    # Orient columns so dominant loading is positive for readability
    for j in range(k):
        idx = int(np.argmax(np.abs(rotated[:, j])))
        if rotated[idx, j] < 0:
            rotated[:, j] *= -1.0

    factor_cols = [f"Factor_{i + 1}" for i in range(k)]
    loadings_df = pd.DataFrame(rotated, index=list(df_items.columns), columns=factor_cols)
    return loadings_df, [float(v) for v in eigvals], kmo, bartlett_stat, bartlett_p


def fit_2pl_irt_mml(
    binary_matrix: np.ndarray,
    item_names: list[str],
    n_quad: int = 21,
    max_iter: int = 30,
    tol: float = 1e-3,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Fit a 2-Parameter Logistic (2PL) IRT model via Marginal Maximum Likelihood EM.

    Args:
        binary_matrix: Array of shape (n_respondents, n_items) with values in {0, 1}.
        item_names: Ordered item identifiers matching matrix columns.
        n_quad: Number of Gauss-Hermite quadrature nodes on [-4, 4].
        max_iter: Maximum EM iterations.
        tol: Convergence threshold on max parameter shift.

    Returns:
        Tuple of (item_parameters_df, eap_theta_estimates, convergence_summary).
    """
    y = np.asarray(binary_matrix, dtype=float)
    n_resp, n_items = y.shape
    mask = ~np.isnan(y)
    y_filled = np.where(mask, y, 0.0)

    nodes = np.linspace(-4.0, 4.0, n_quad)
    log_weights = -0.5 * nodes**2
    log_weights = log_weights - logsumexp(log_weights)

    # Smart initial values from item endorsement rate & point-biserial correlation
    p_obs = np.clip(np.nanmean(y, axis=0), 0.03, 0.97)
    b = np.clip(-np.log(p_obs / (1.0 - p_obs)), -3.0, 3.0)
    total_score = np.nansum(y, axis=1)
    a = np.ones(n_items, dtype=float)
    for j in range(n_items):
        valid = mask[:, j]
        if valid.sum() > 10 and np.std(y_filled[valid, j]) > 1e-6 and np.std(total_score[valid]) > 1e-6:
            r = np.corrcoef(y_filled[valid, j], total_score[valid])[0, 1]
            a[j] = float(np.clip(1.7 * r / max(np.sqrt(max(1.0 - r**2, 0.05)), 0.1), 0.5, 2.5))

    converged = False
    iters_run = 0
    marginal_ll = 0.0
    posterior = np.zeros((n_resp, n_quad), dtype=float)

    for it in range(1, max_iter + 1):
        iters_run = it
        # E-step: compute log-likelihood matrix (n_resp, n_quad)
        logits = a[:, None] * (nodes[None, :] - b[:, None])  # (n_items, n_quad)
        p_mat = np.clip(expit(logits), 1e-9, 1.0 - 1e-9)
        log_p = np.log(p_mat)
        log_q = np.log(1.0 - p_mat)

        ll_q = (y_filled @ log_p) + ((mask & (y_filled == 0.0)).astype(float) @ log_q)
        log_joint = ll_q + log_weights[None, :]
        log_norm = logsumexp(log_joint, axis=1, keepdims=True)
        marginal_ll = float(log_norm.sum())
        posterior = np.exp(log_joint - log_norm)

        # Sufficient statistics per item and quadrature node
        n_k = np.clip(mask.astype(float).T @ posterior, 1e-9, None)  # (n_items, n_quad)
        r_k = y_filled.T @ posterior  # (n_items, n_quad)

        # M-step: maximize expected complete-data log-likelihood with mild stabilizing priors
        a_new = np.empty_like(a)
        b_new = np.empty_like(b)
        for j in range(n_items):
            rk = r_k[j]
            nk = n_k[j]

            def neg_q_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
                aj, bj = params
                lin = aj * (nodes - bj)
                pj = expit(lin)
                pj_safe = np.clip(pj, 1e-9, 1.0 - 1e-9)
                ll = np.sum(rk * np.log(pj_safe) + (nk - rk) * np.log(1.0 - pj_safe))
                # Weak Gaussian priors on log(a) and b to prevent runaway slopes
                log_a = np.log(max(aj, 1e-6))
                prior = -0.5 * ((log_a - 0.15) / 0.75) ** 2 - 0.5 * (bj / 2.2) ** 2
                diff = rk - nk * pj
                d_aj = np.sum(diff * (nodes - bj)) - ((log_a - 0.15) / (0.75**2 * max(aj, 1e-6)))
                d_bj = np.sum(diff * (-aj)) - (bj / (2.2**2))
                return float(-(ll + prior)), np.array([-d_aj, -d_bj], dtype=float)

            res = minimize(
                neg_q_and_grad,
                x0=np.array([a[j], b[j]], dtype=float),
                jac=True,
                method="L-BFGS-B",
                bounds=[(0.25, 3.5), (-4.0, 4.0)],
            )
            a_new[j], b_new[j] = res.x

        max_shift = float(max(np.max(np.abs(a_new - a)), np.max(np.abs(b_new - b))))
        a, b = a_new, b_new
        if max_shift < tol:
            converged = True
            break

    # Final EAP ability estimates & posterior SE
    eap_theta = posterior @ nodes
    eap_var = np.sum(posterior * (nodes[None, :] - eap_theta[:, None]) ** 2, axis=1)
    eap_se = np.sqrt(np.clip(eap_var, 1e-9, None))

    # Peak Fisher information for each item occurs at theta = b_i with value 0.25 * a_i^2
    items_df = pd.DataFrame(
        {
            "item": item_names,
            "discrimination_a": np.round(a, 4),
            "difficulty_b": np.round(b, 4),
            "peak_info": np.round(0.25 * a**2, 4),
            "endorsement_rate": np.round(p_obs, 4),
        }
    )
    info = {
        "converged": converged,
        "iterations": iters_run,
        "marginal_log_likelihood": round(marginal_ll, 2),
        "mean_eap_se": round(float(np.mean(eap_se)), 4),
        "mean_discrimination": round(float(np.mean(a)), 4),
        "difficulty_range": [round(float(np.min(b)), 3), round(float(np.max(b)), 3)],
    }
    return items_df, eap_theta, info


def run_psychometric_audit(
    df: pd.DataFrame,
    item_columns: list[str] | None = None,
    reverse_items: list[str] | None = None,
    construct_map: dict[str, list[str]] | None = None,
    completion_time_col: str = "completion_seconds",
    speeder_threshold_seconds: float = 45.0,
    scale_min: float = 1.0,
    scale_max: float = 5.0,
    run_irt: bool = True,
) -> PsychometricAuditResult:
    """Execute end-to-end psychometric quality audit, EFA, and optional 2PL IRT calibration.

    Args:
        df: Raw respondent-level DataFrame.
        item_columns: Likert item columns. Auto-detected if omitted (numeric item cols).
        reverse_items: Subset of item_columns to reverse-code.
        construct_map: Optional mapping of construct name -> item list.
        completion_time_col: Column storing survey completion duration in seconds.
        speeder_threshold_seconds: Minimum valid completion time.
        scale_min: Minimum Likert scale anchor.
        scale_max: Maximum Likert scale anchor.
        run_irt: Whether to run 2PL IRT MML-EM calibration on dichotomized items.

    Returns:
        PsychometricAuditResult containing summary metrics and intermediate tables.
    """
    if df.empty:
        raise ValueError("Input survey DataFrame cannot be empty.")

    work = df.copy()
    if item_columns is None:
        excluded = {completion_time_col, "respondent_id", "id", "true_anomaly", "feedback_text"}
        item_columns = [
            c for c in work.columns
            if c not in excluded and pd.api.types.is_numeric_dtype(work[c])
        ]
    if len(item_columns) < 4:
        raise ValueError("At least 4 numeric Likert item columns are required for psychometric auditing.")

    for col in item_columns:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    rev_set = set(c for c in (reverse_items or []) if c in item_columns)
    if construct_map is None:
        n_groups = max(1, min(4, len(item_columns) // 3))
        chunks = np.array_split(item_columns, n_groups)
        construct_map = {f"Construct_{i + 1}": list(ch) for i, ch in enumerate(chunks)}

    # Anomaly detection before reverse-coding (straight-liners have zero raw variance)
    raw_items = work[item_columns].to_numpy(dtype=float)
    row_std = np.nanstd(raw_items, axis=1)
    is_straightliner = np.isfinite(row_std) & (row_std < 1e-6)

    if completion_time_col in work.columns:
        comp_time = pd.to_numeric(work[completion_time_col], errors="coerce")
        is_speeder = (comp_time < speeder_threshold_seconds).fillna(False).to_numpy()
    else:
        is_speeder = np.zeros(len(work), dtype=bool)

    miss_frac = np.isnan(raw_items).mean(axis=1)
    is_high_missing = miss_frac > 0.30

    # Reverse-code for contradiction & reliability checks
    coded = work.copy()
    for col in rev_set:
        coded[col] = (scale_min + scale_max) - coded[col]

    # Contradictory responders: extreme gap between forward and reverse items within a construct
    is_contradictory = np.zeros(len(work), dtype=bool)
    if rev_set:
        for cols in construct_map.values():
            pos_cols = [c for c in cols if c in item_columns and c not in rev_set]
            r_cols = [c for c in cols if c in rev_set]
            if pos_cols and r_cols:
                raw_pos = work[pos_cols].mean(axis=1)
                raw_rev = work[r_cols].mean(axis=1)
                # Contradictory if responder gives same extreme answer to both forward & reverse wording
                both_high = (raw_pos >= scale_max - 0.6) & (raw_rev >= scale_max - 0.6)
                both_low = (raw_pos <= scale_min + 0.6) & (raw_rev <= scale_min + 0.6)
                is_contradictory |= (both_high | both_low).fillna(False).to_numpy()

    # Mutually exclusive primary flag priority
    flags = np.full(len(work), "clean", dtype=object)
    flags[is_high_missing] = "high_missing"
    flags[is_straightliner] = "straight_liner"
    flags[is_contradictory & ~is_straightliner] = "contradictory"
    flags[is_speeder] = "speeder"

    removed_mask = flags != "clean"
    id_col = "respondent_id" if "respondent_id" in work.columns else None
    anomaly_log = pd.DataFrame(
        {
            "respondent_id": work[id_col].astype(str) if id_col else [f"R{i:04d}" for i in range(len(work))],
            "flag": flags,
            "is_speeder": is_speeder,
            "is_straight_liner": is_straightliner,
            "is_contradictory": is_contradictory,
            "is_high_missing": is_high_missing,
            "missing_pct": np.round(miss_frac * 100.0, 2),
        }
    )

    cleaned_df = coded.loc[~removed_mask].copy().reset_index(drop=True)
    # Median-impute small residual MCAR values for EFA/IRT matrix stability
    for col in item_columns:
        med = float(cleaned_df[col].median()) if cleaned_df[col].notna().any() else (scale_min + scale_max) / 2.0
        cleaned_df[col] = cleaned_df[col].fillna(med)

    # Reliability before vs after sanitization
    rel_rows: list[dict[str, Any]] = []
    for cname, cols in construct_map.items():
        valid_cols = [c for c in cols if c in item_columns]
        if len(valid_cols) < 2:
            continue
        raw_alpha = _cronbach_alpha(coded[valid_cols].to_numpy(dtype=float))
        clean_alpha = _cronbach_alpha(cleaned_df[valid_cols].to_numpy(dtype=float))
        rel_rows.append(
            {
                "construct": cname,
                "n_items": len(valid_cols),
                "raw_alpha": round(raw_alpha, 4),
                "clean_alpha": round(clean_alpha, 4),
                "alpha_lift": round(clean_alpha - raw_alpha, 4),
                "passes_0_70": bool(clean_alpha >= 0.70),
            }
        )
    reliability_table = pd.DataFrame(rel_rows)

    n_factors = max(1, min(len(construct_map), len(item_columns) // 2))
    loadings_df, eigvals, kmo, bartlett_stat, bartlett_p = _principal_axis_efa(
        cleaned_df[item_columns], n_factors=n_factors
    )
    cross_loaders = [
        str(idx) for idx, row in loadings_df.iterrows() if int((np.abs(row.to_numpy()) >= 0.40).sum()) >= 2
    ]

    irt_params_df: pd.DataFrame | None = None
    theta_est: np.ndarray | None = None
    irt_info: dict[str, Any] = {}
    if run_irt and len(cleaned_df) >= 30:
        midpoint = (scale_min + scale_max) / 2.0
        binary = (cleaned_df[item_columns].to_numpy(dtype=float) > midpoint).astype(float)
        irt_params_df, theta_est, irt_info = fit_2pl_irt_mml(binary, item_columns)

    flag_counts = {
        k: int(v) for k, v in pd.Series(flags[removed_mask]).value_counts().to_dict().items()
    }
    mean_raw_alpha = float(reliability_table["raw_alpha"].mean()) if not reliability_table.empty else 0.0
    mean_clean_alpha = float(reliability_table["clean_alpha"].mean()) if not reliability_table.empty else 0.0

    summary: dict[str, Any] = {
        "raw_respondents": int(len(work)),
        "retained_respondents": int(len(cleaned_df)),
        "removed_respondents": int(removed_mask.sum()),
        "removal_rate_pct": round(float(removed_mask.mean() * 100.0), 2),
        "flag_breakdown": flag_counts,
        "mean_raw_alpha": round(mean_raw_alpha, 4),
        "mean_clean_alpha": round(mean_clean_alpha, 4),
        "alpha_lift": round(mean_clean_alpha - mean_raw_alpha, 4),
        "construct_reliability": rel_rows,
        "efa": {
            "kmo": round(kmo, 4),
            "bartlett_chi2": round(bartlett_stat, 2),
            "bartlett_p": float(bartlett_p),
            "n_factors": int(n_factors),
            "cross_loading_items": cross_loaders,
            "top_eigenvalues": [round(v, 3) for v in eigvals[: min(8, len(eigvals))]],
        },
        "irt_2pl": irt_info,
    }
    logger.info(
        "psychometric_audit_complete raw=%d retained=%d kmo=%.3f mean_alpha=%.3f",
        summary["raw_respondents"],
        summary["retained_respondents"],
        kmo,
        mean_clean_alpha,
    )
    return PsychometricAuditResult(
        summary=summary,
        cleaned_df=cleaned_df,
        anomaly_log=anomaly_log,
        reliability_table=reliability_table,
        factor_loadings=loadings_df,
        eigenvalues=eigvals,
        irt_parameters=irt_params_df,
        theta_estimates=theta_est,
    )
