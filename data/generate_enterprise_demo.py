"""Deterministic enterprise demo dataset generator & showcase artifact builder.

Generates realistic multi-table synthetic SaaS + Survey + Open-Ended Text data (seed=42),
runs all BehaviorOS engines end-to-end, writes 1200x700 static PNG charts, interactive
Plotly HTML charts, a boardroom PDF diagnostic memo, and the GitHub Pages docs/index.html.
"""

from __future__ import annotations

import html
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.engines.causal_uplift_engine import run_causal_uplift_simulation
from backend.engines.nlp_friction_engine import extract_friction_themes
from backend.engines.psychometric_engine import run_psychometric_audit
from backend.engines.report_compiler import compile_boardroom_memo_pdf

DATA_DIR = REPO_ROOT / "data"
OUT_DIR = REPO_ROOT / "outputs"
DOCS_DIR = REPO_ROOT / "docs"


def generate_survey_data(n_respondents: int = 1500, seed: int = 42) -> tuple[pd.DataFrame, list[str], list[str], dict[str, list[str]]]:
    """Generate a 16-item, 4-construct Likert survey with injected response anomalies."""
    rng = np.random.default_rng(seed)
    construct_map = {
        "Trust": ["TR_1", "TR_2", "TR_3", "TR_4_R"],
        "Usability": ["US_1", "US_2", "US_3", "US_4_R"],
        "Value": ["VL_1", "VL_2", "VL_3", "VL_4_R"],
        "Adoption": ["AD_1", "AD_2", "AD_3", "AD_4_R"],
    }
    item_cols = [c for cols in construct_map.values() for c in cols]
    reverse_items = ["TR_4_R", "US_4_R", "VL_4_R", "AD_4_R"]

    # Mildly correlated latent constructs
    cov = np.array([
        [1.0, 0.35, 0.40, 0.45],
        [0.35, 1.0, 0.40, 0.42],
        [0.40, 0.40, 1.0, 0.48],
        [0.45, 0.42, 0.48, 1.0],
    ])
    latent = rng.multivariate_normal(np.zeros(4), cov, size=n_respondents)

    data: dict[str, Any] = {
        "respondent_id": [f"RESP_{i:04d}" for i in range(1, n_respondents + 1)],
        "completion_seconds": np.clip(rng.normal(225, 58, size=n_respondents), 60, 520).round(1),
        "true_anomaly": np.full(n_respondents, "clean", dtype=object),
    }

    loadings = [0.85, 0.80, 0.78, -0.76]
    for g_idx, (cname, cols) in enumerate(construct_map.items()):
        for j_idx, col in enumerate(cols):
            raw = 3.1 + loadings[j_idx] * latent[:, g_idx] + rng.normal(0, 0.55, size=n_respondents)
            data[col] = np.clip(np.rint(raw), 1, 5).astype(float)

    df = pd.DataFrame(data)
    perm = rng.permutation(n_respondents)
    n_speed = int(0.07 * n_respondents)
    n_straight = int(0.06 * n_respondents)
    n_contra = int(0.04 * n_respondents)

    speed_idx = perm[:n_speed]
    straight_idx = perm[n_speed : n_speed + n_straight]
    contra_idx = perm[n_speed + n_straight : n_speed + n_straight + n_contra]

    df.loc[speed_idx, "completion_seconds"] = rng.uniform(14, 39, size=n_speed).round(1)
    for col in item_cols:
        df.loc[speed_idx, col] = rng.integers(1, 6, size=n_speed).astype(float)
    df.loc[speed_idx, "true_anomaly"] = "speeder"

    straight_vals = rng.choice([1.0, 3.0, 5.0], size=n_straight)
    for col in item_cols:
        df.loc[straight_idx, col] = straight_vals
    df.loc[straight_idx, "true_anomaly"] = "straight_liner"

    for col in item_cols:
        df.loc[contra_idx, col] = 5.0
    df.loc[contra_idx, "true_anomaly"] = "contradictory"

    # Inject 1.5% MCAR missing values on clean rows
    clean_idx = df.index[df["true_anomaly"] == "clean"].to_numpy()
    for col in item_cols:
        miss_pick = rng.choice(clean_idx, size=max(1, int(0.015 * len(clean_idx))), replace=False)
        df.loc[miss_pick, col] = np.nan

    return df, item_cols, reverse_items, construct_map


def generate_feedback_text(n_rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate realistic multi-theme SaaS customer feedback comments."""
    rng = np.random.default_rng(seed + 1)
    templates = {
        "Hidden Fee Anxiety": [
            "Surprised by hidden fees after trial billing started without clear pricing breakdown.",
            "The billing invoice included an unexpected cost and expensive add-on fee I never saw.",
            "Opaque pricing and hidden charges made our finance team hesitate to approve renewal.",
        ],
        "Onboarding Confusion": [
            "Onboarding setup felt confusing with too many unclear steps before seeing the dashboard.",
            "First-time setup guide was cluttered and left our team stuck during initial configuration.",
            "Unclear onboarding steps slowed down getting started and felt overwhelming.",
        ],
        "Support Delay": [
            "Waiting four days for a support ticket reply delayed our production rollout.",
            "Support agent response was slow and our urgent email stayed ignored over the weekend.",
            "Ticket delays and slow support response times hurt trust during migration.",
        ],
        "Performance & Latency": [
            "Mobile dashboard loading is slow with frequent timeout errors on weak network links.",
            "Heavy reports lag badly and the browser tab crashed twice during peak load.",
            "Noticeable latency and slow loading screens frustrate daily field analysts.",
        ],
        "Core Product Value": [
            "Love the clear executive dashboards—fast, accurate insights saved our team hours weekly.",
            "Great simple workflow that made our monthly analytics report reliable and intuitive.",
            "Helpful automated summary saved us huge effort and earned quick leadership trust.",
        ],
    }
    probs = [0.24, 0.22, 0.17, 0.17, 0.20]
    labels = list(templates.keys())
    rows = []
    for i in range(n_rows):
        label = str(rng.choice(labels, p=probs))
        text = str(rng.choice(templates[label]))
        rows.append({"feedback_id": f"FB_{i + 1:04d}", "feedback_text": text, "true_theme": label})
    return pd.DataFrame(rows)


def generate_uplift_cohort(n_users: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Generate a randomized retention nudge dataset with non-linear uplift heterogeneity."""
    rng = np.random.default_rng(seed + 2)
    engagement = rng.uniform(0.0, 1.0, size=n_users)
    onboarding_steps = np.clip(np.rint(1 + 5.5 * engagement + rng.normal(0, 0.9, size=n_users)), 0, 7).astype(int)
    tab_switches = np.clip(np.rint(14 - 9 * engagement + rng.normal(0, 2.2, size=n_users)), 1, 24).astype(int)
    ttfv_mins = np.clip(np.exp(3.4 - 1.9 * engagement + rng.normal(0, 0.35, size=n_users)), 2, 180).round(1)
    support_tickets = rng.poisson(np.clip(2.0 - 1.2 * engagement, 0.2, 3.0), size=n_users)
    weekly_active = np.clip(np.rint(0.5 + 5.5 * engagement + rng.normal(0, 0.9, size=n_users)), 0, 7).astype(int)
    treatment = rng.binomial(1, 0.5, size=n_users)

    # Baseline retention & bell-shaped Persuadables lift (annoyance on high-engagement power users)
    base_prob = 1.0 / (1.0 + np.exp(-(3.4 * (engagement - 0.50) - 0.08 * tab_switches + 0.14 * onboarding_steps)))
    true_cate = (
        0.24 * np.exp(-((engagement - 0.45) / 0.17) ** 2)
        - 0.08 * np.clip((engagement - 0.72) / 0.28, 0.0, 1.0)
    )
    retain_prob = np.clip(base_prob + treatment * true_cate, 0.02, 0.98)
    retained = rng.binomial(1, retain_prob, size=n_users)

    # Tenure days for Kaplan-Meier curves
    friction_cohort = np.where(
        tab_switches >= 11, "High Friction", np.where(tab_switches >= 7, "Moderate Friction", "Low Friction")
    )
    tenure_raw = np.where(
        retained == 1,
        180.0,
        np.clip(rng.exponential(scale=np.clip(110 - 6.5 * tab_switches, 22, 120)), 3, 178),
    )

    return pd.DataFrame(
        {
            "account_id": [f"ACC_{i + 1:05d}" for i in range(n_users)],
            "engagement_score": np.round(engagement, 4),
            "onboarding_steps_completed": onboarding_steps,
            "tab_switches_first_session": tab_switches,
            "time_to_first_value_mins": ttfv_mins,
            "support_tickets": support_tickets,
            "weekly_active_days": weekly_active,
            "friction_cohort": friction_cohort,
            "treatment": treatment,
            "retained": retained,
            "tenure_days": np.round(tenure_raw, 1),
            "true_cate": np.round(true_cate, 4),
        }
    )


def _export_psychometric_charts(psych_res: Any) -> None:
    """Save 1200x700 PNG + interactive Plotly HTML for psychometric reliability & IRT."""
    rel = psych_res.reliability_table
    irt = psych_res.irt_parameters

    # Matplotlib PNG (exact 1200x700)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    fig.subplots_adjust(left=0.07, right=0.96, top=0.80, bottom=0.14, wspace=0.28)
    x = np.arange(len(rel))
    w = 0.36
    ax1.bar(x - w / 2, rel["raw_alpha"], width=w, color="#94a3b8", label="Raw Alpha")
    ax1.bar(x + w / 2, rel["clean_alpha"], width=w, color="#0284c7", label="Sanitized Alpha")
    ax1.axhline(0.70, color="#dc2626", linestyle="--", linewidth=1.3, label="0.70 Benchmark")
    ax1.set_xticks(x)
    ax1.set_xticklabels(rel["construct"], fontsize=9.5, color="#0f172a")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Cronbach's Alpha", fontsize=10, color="#0f172a")
    ax1.set_title("Construct Reliability: Raw vs Sanitized", fontsize=11.5, fontweight="bold", color="#0f172a")
    ax1.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    if irt is not None and not irt.empty:
        sc = ax2.scatter(
            irt["difficulty_b"], irt["discrimination_a"],
            s=85, c=irt["peak_info"], cmap="viridis", edgecolor="#0f172a", linewidth=0.6, alpha=0.9,
        )
        for _, row in irt.iterrows():
            ax2.annotate(
                str(row["item"]), (row["difficulty_b"], row["discrimination_a"]),
                xytext=(4, 4), textcoords="offset points", fontsize=7.5, color="#334155",
            )
        cbar = fig.colorbar(sc, ax=ax2, pad=0.02)
        cbar.set_label("Peak Fisher Info", fontsize=8.5, color="#334155")
        b_min, b_max = float(irt["difficulty_b"].min()), float(irt["difficulty_b"].max())
        a_min, a_max = float(irt["discrimination_a"].min()), float(irt["discrimination_a"].max())
        ax2.set_xlim(b_min - 0.08, b_max + 0.14)
        ax2.set_ylim(a_min - 0.05, a_max + 0.06)
    ax2.set_xlabel("Item Difficulty (b)", fontsize=10, color="#0f172a")
    ax2.set_ylabel("Item Discrimination (a)", fontsize=10, color="#0f172a")
    ax2.set_title("2PL IRT Item Parameter Map (MML-EM)", fontsize=11.5, fontweight="bold", color="#0f172a")
    ax2.grid(color="#e2e8f0", linewidth=0.8)
    ax2.set_axisbelow(True)

    s = psych_res.summary
    fig.suptitle(
        "BehaviorOS Psychometric Sanitization & 2PL IRT Diagnostics",
        fontsize=14.5, fontweight="bold", color="#0f172a", y=0.95,
    )
    fig.text(
        0.5, 0.89,
        f"Retained {s['retained_respondents']:,}/{s['raw_respondents']:,} respondents  |  "
        f"Mean Alpha: {s['mean_raw_alpha']:.3f} -> {s['mean_clean_alpha']:.3f}  |  "
        f"KMO = {s['efa']['kmo']:.3f}  |  Synthetic Demo (seed=42)",
        ha="center", fontsize=9.5, color="#475569", parse_math=False,
    )
    fig.savefig(OUT_DIR / "psychometric_irt_overview.png", dpi=100, facecolor="#FFFFFF")
    plt.close(fig)

    # Interactive Plotly HTML
    pfig = make_subplots(rows=1, cols=2, subplot_titles=("Construct Cronbach's Alpha", "2PL IRT Item Map (a vs b)"))
    pfig.add_trace(go.Bar(name="Raw Alpha", x=rel["construct"], y=rel["raw_alpha"], marker_color="#94a3b8"), row=1, col=1)
    pfig.add_trace(go.Bar(name="Sanitized Alpha", x=rel["construct"], y=rel["clean_alpha"], marker_color="#0284c7"), row=1, col=1)
    pfig.add_hline(y=0.70, line_dash="dash", line_color="#dc2626", row=1, col=1)
    if irt is not None and not irt.empty:
        pfig.add_trace(
            go.Scatter(
                name="Items", x=irt["difficulty_b"], y=irt["discrimination_a"], mode="markers+text",
                text=irt["item"], textposition="top center",
                marker=dict(size=12, color=irt["peak_info"], colorscale="Viridis", showscale=True),
            ),
            row=1, col=2,
        )
    pfig.update_layout(
        title="BehaviorOS Psychometric Audit & 2PL IRT Calibration",
        template="plotly_white", barmode="group", height=580,
    )
    pfig.write_html(OUT_DIR / "psychometric_irt_overview.html", include_plotlyjs="cdn")


def _export_nlp_charts(nlp_res: Any) -> None:
    """Save 1200x700 PNG + interactive Plotly HTML for qualitative friction themes."""
    tt = nlp_res.theme_table.sort_values("count", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    fig.subplots_adjust(left=0.19, right=0.95, top=0.80, bottom=0.14, wspace=0.32)

    colors = ["#ef4444" if v < 0 else "#10b981" for v in tt["mean_sentiment"]]
    ax1.barh(tt["theme"], tt["share_pct"], color="#6366f1", edgecolor="#0f172a", linewidth=0.4)
    for idx, (_, row) in enumerate(tt.iterrows()):
        ax1.text(row["share_pct"] + 0.5, idx, f"{row['share_pct']:.1f}% ({row['count']})", va="center", fontsize=8.5, color="#0f172a")
    ax1.set_xlim(0, max(tt["share_pct"].max() * 1.32, 10))
    ax1.set_xlabel("Share of Feedback (%)", fontsize=10, color="#0f172a")
    ax1.set_title("Extracted Theme Volume", fontsize=11.5, fontweight="bold", color="#0f172a")
    ax1.grid(axis="x", color="#e2e8f0", linewidth=0.8)
    ax1.set_axisbelow(True)

    ax2.barh(tt["theme"], tt["mean_sentiment"], color=colors, edgecolor="#0f172a", linewidth=0.4)
    ax2.axvline(0.0, color="#334155", linewidth=1.0)
    ax2.set_xlim(-1.05, 1.05)
    ax2.set_xlabel("Mean Lexicon Sentiment (-1 to +1)", fontsize=10, color="#0f172a")
    ax2.set_title("Theme Sentiment Polarity", fontsize=11.5, fontweight="bold", color="#0f172a")
    ax2.grid(axis="x", color="#e2e8f0", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.set_yticklabels([])

    s = nlp_res.summary
    fig.suptitle(
        "BehaviorOS NLP Qualitative Friction Intelligence (TF-IDF + NMF)",
        fontsize=14.5, fontweight="bold", color="#0f172a", y=0.95,
    )
    fig.text(
        0.5, 0.89,
        f"{s['total_texts']:,} comments coded into {s['n_topics']} themes  |  "
        f"Top Theme: {s['top_theme']}  |  Overall Sentiment: {s['overall_mean_sentiment']:+.3f}  |  CPU-only",
        ha="center", fontsize=9.5, color="#475569", parse_math=False,
    )
    fig.savefig(OUT_DIR / "nlp_friction_themes.png", dpi=100, facecolor="#FFFFFF")
    plt.close(fig)

    pfig = make_subplots(rows=1, cols=2, subplot_titles=("Theme Share (%)", "Mean Sentiment Polarity"))
    pfig.add_trace(go.Bar(y=tt["theme"], x=tt["share_pct"], orientation="h", name="Share %", marker_color="#6366f1"), row=1, col=1)
    pfig.add_trace(
        go.Bar(y=tt["theme"], x=tt["mean_sentiment"], orientation="h", name="Sentiment",
               marker_color=["#ef4444" if v < 0 else "#10b981" for v in tt["mean_sentiment"]]),
        row=1, col=2,
    )
    pfig.update_layout(title="BehaviorOS Qualitative Friction Themes", template="plotly_white", height=580, showlegend=False)
    pfig.write_html(OUT_DIR / "nlp_friction_themes.html", include_plotlyjs="cdn")


def _export_uplift_charts(uplift_res: Any) -> None:
    """Save 1200x700 PNG + interactive Plotly HTML for KM survival, Qini, and policy ROI."""
    sweep = uplift_res.roi_sweep
    km = uplift_res.survival_curves
    s = uplift_res.summary

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    fig.subplots_adjust(left=0.07, right=0.96, top=0.80, bottom=0.14, wspace=0.25)

    km_colors = {"Low Friction": "#10b981", "Moderate Friction": "#f59e0b", "High Friction": "#ef4444"}
    for label, curve in km.items():
        ax1.plot(curve["days"], np.array(curve["survival"]) * 100.0, linewidth=2.2, label=label, color=km_colors.get(label, "#0284c7"))
    ax1.set_xlabel("Tenure (Days)", fontsize=10, color="#0f172a")
    ax1.set_ylabel("Survival Probability (%)", fontsize=10, color="#0f172a")
    ax1.set_ylim(0, 105)
    ax1.set_title("Kaplan-Meier Survival by Cognitive Friction", fontsize=11.5, fontweight="bold", color="#0f172a")
    ax1.grid(color="#e2e8f0", linewidth=0.8)
    ax1.legend(loc="lower left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    ax2.plot(sweep["pct_targeted"], sweep["net_profit_usd"], marker="o", linewidth=2.2, color="#0284c7", label="Uplift Policy Profit")
    ax2.axhline(0, color="#64748b", linewidth=0.9, linestyle=":")
    ax2.axhline(s["treat_all_net_profit_usd"], color="#ef4444", linewidth=1.4, linestyle="--", label=f"Treat-All (${s['treat_all_net_profit_usd']:,.0f})")
    ax2.scatter([s["optimal_targeting_pct"]], [s["optimal_net_profit_usd"]], s=120, color="#10b981", zorder=5, edgecolor="#0f172a")
    y_max = float(max(sweep["net_profit_usd"].max(), s["optimal_net_profit_usd"]))
    ax2.set_ylim(min(0.0, float(sweep["net_profit_usd"].min())) - 60, y_max * 1.18)
    ax2.annotate(
        f"Optimal: Top {s['optimal_targeting_pct']}%\n${s['optimal_net_profit_usd']:,.0f}",
        xy=(s["optimal_targeting_pct"], s["optimal_net_profit_usd"]),
        xytext=(s["optimal_targeting_pct"] - 28, y_max * 1.05),
        fontsize=8.5, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ecfdf5", edgecolor="#10b981", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.2),
    )
    ax2.set_xlabel("Holdout Cohort Targeted (%)", fontsize=10, color="#0f172a")
    ax2.set_ylabel("Net Policy Profit (USD)", fontsize=10, color="#0f172a")
    ax2.set_title("Net Policy ROI Curve (T-Learner Uplift)", fontsize=11.5, fontweight="bold", color="#0f172a")
    ax2.grid(color="#e2e8f0", linewidth=0.8)
    ax2.legend(loc="lower left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    fig.suptitle(
        "BehaviorOS Causal Retention Survival & Uplift Budget Optimizer",
        fontsize=14.5, fontweight="bold", color="#0f172a", y=0.95,
    )
    fig.text(
        0.5, 0.89,
        f"Holdout N={s['holdout_users']:,}  |  Qini Coef: {s['qini_coefficient']:.2f}  |  "
        f"Optimal Top {s['optimal_targeting_pct']}%: ${s['optimal_net_profit_usd']:,.0f} vs Treat-All ${s['treat_all_net_profit_usd']:,.0f}",
        ha="center", fontsize=9.5, color="#475569", parse_math=False,
    )
    fig.savefig(OUT_DIR / "causal_uplift_roi.png", dpi=100, facecolor="#FFFFFF")
    plt.close(fig)

    pfig = make_subplots(rows=1, cols=2, subplot_titles=("Kaplan-Meier Survival Curves", "Net Policy Profit vs % Targeted"))
    for label, curve in km.items():
        pfig.add_trace(go.Scatter(x=curve["days"], y=np.array(curve["survival"]) * 100.0, name=label, mode="lines"), row=1, col=1)
    pfig.add_trace(go.Scatter(x=sweep["pct_targeted"], y=sweep["net_profit_usd"], name="Net Profit ($)", mode="lines+markers", line=dict(color="#0284c7", width=3)), row=1, col=2)
    pfig.add_hline(y=s["treat_all_net_profit_usd"], line_dash="dash", line_color="#ef4444", row=1, col=2)
    pfig.update_layout(title="BehaviorOS Survival & Uplift ROI Optimizer", template="plotly_white", height=580)
    pfig.write_html(OUT_DIR / "causal_uplift_roi.html", include_plotlyjs="cdn")


def _build_docs_showcase(metrics: dict[str, Any]) -> None:
    """Copy Plotly HTML charts into docs/ and generate self-contained GitHub Pages showcase."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    html_files = ["psychometric_irt_overview.html", "nlp_friction_themes.html", "causal_uplift_roi.html"]
    for fn in html_files:
        shutil.copy2(OUT_DIR / fn, DOCS_DIR / fn)

    ps = metrics["psychometrics"]
    ns = metrics["nlp_friction"]
    us = metrics["causal_uplift"]

    cards = [
        ("Survey Hygiene", f"{ps['retained_respondents']:,} / {ps['raw_respondents']:,}", f"Alpha {ps['mean_raw_alpha']:.3f} -> {ps['mean_clean_alpha']:.3f}"),
        ("EFA & 2PL IRT", f"KMO {ps['efa']['kmo']:.3f}", f"IRT converged ({ps['irt_2pl'].get('iterations', 0)} iters)"),
        ("NLP Themes", f"{ns['n_topics']} themes", f"{ns['total_texts']:,} comments coded"),
        ("Uplift Net Profit", f"${us['optimal_net_profit_usd']:,.0f}", f"+${us['profit_gain_vs_treat_all_usd']:,.0f} vs Treat-All"),
    ]
    kpi_html = "\n".join(
        f'<div class="kpi"><div class="kpi-label">{html.escape(a)}</div><div class="kpi-value">{html.escape(b)}</div><div class="kpi-sub">{html.escape(c)}</div></div>'
        for a, b, c in cards
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>BehaviorOS Engine — Full-Stack Behavioral Intelligence SaaS | TanveerD1</title>
  <style>
    :root {{ --bg:#0b1120; --surface:#111827; --surface2:#1e293b; --border:#273449; --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Inter,sans-serif; background:radial-gradient(circle at top right, rgba(56,189,248,0.10), transparent 45%), var(--bg); color:var(--text); line-height:1.5; }}
    .wrap {{ max-width:1280px; margin:0 auto; padding:28px 20px 52px; }}
    header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-start; gap:16px; padding-bottom:22px; border-bottom:1px solid var(--border); }}
    .eyebrow {{ display:inline-block; font-size:12px; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; color:var(--accent); margin-bottom:8px; }}
    h1 {{ margin:0; font-size:clamp(1.7rem,3vw,2.4rem); letter-spacing:-0.02em; }}
    .subtitle {{ margin:8px 0 0; max-width:780px; color:var(--muted); }}
    .actions {{ display:flex; gap:10px; flex-wrap:wrap; }}
    .btn {{ display:inline-flex; align-items:center; padding:9px 16px; border-radius:8px; font-size:0.88rem; font-weight:600; text-decoration:none; border:1px solid var(--border); color:var(--text); background:var(--surface); }}
    .btn.primary {{ background:var(--accent); color:#0b1120; border-color:var(--accent); }}
    .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin:24px 0; }}
    .kpi {{ background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:16px 18px; }}
    .kpi-label {{ font-size:0.75rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); }}
    .kpi-value {{ font-size:1.55rem; font-weight:700; margin-top:4px; color:#fff; }}
    .kpi-sub {{ font-size:0.83rem; color:var(--accent); margin-top:2px; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:14px; margin:18px 0 24px; }}
    .card {{ background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:16px 18px; }}
    .card h3 {{ margin:0 0 8px; font-size:1rem; color:#fff; }}
    .card p, .card li {{ margin:4px 0; font-size:0.88rem; color:var(--muted); }}
    .tabs {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }}
    .tab {{ cursor:pointer; padding:9px 14px; border-radius:8px; border:1px solid var(--border); background:var(--surface); color:var(--muted); font-size:0.88rem; font-weight:600; }}
    .tab.active {{ background:var(--surface2); color:#fff; border-color:var(--accent); }}
    .viewer {{ background:#fff; border:1px solid var(--border); border-radius:12px; overflow:hidden; box-shadow:0 18px 40px rgba(0,0,0,0.35); }}
    .vbar {{ display:flex; justify-content:space-between; align-items:center; padding:10px 14px; background:var(--surface); border-bottom:1px solid var(--border); font-size:0.86rem; color:var(--muted); }}
    .vbar a {{ color:var(--accent); text-decoration:none; font-weight:600; }}
    iframe {{ width:100%; height:640px; border:0; display:block; background:#fff; }}
    code {{ background:#0f172a; padding:2px 6px; border-radius:5px; color:#7dd3fc; font-size:0.82rem; }}
    footer {{ margin-top:34px; padding-top:16px; border-top:1px solid var(--border); font-size:0.84rem; color:var(--muted); display:flex; flex-wrap:wrap; justify-content:space-between; gap:10px; }}
    footer a {{ color:var(--accent); text-decoration:none; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <span class="eyebrow">Flagship Full-Stack SaaS Monorepo · FastAPI + SQLAlchemy + Streamlit</span>
        <h1>BehaviorOS Engine</h1>
        <p class="subtitle">Multi-tenant behavioral intelligence platform uniting psychometric survey sanitization, 2PL IRT calibration, TF-IDF/NMF qualitative friction extraction, Kaplan-Meier survival analysis, LightGBM T-Learner uplift ROI optimization, and FPDF2 boardroom memo generation.</p>
      </div>
      <div class="actions">
        <a class="btn primary" href="https://github.com/TanveerD1/behavior-os-engine" target="_blank" rel="noopener">View Source on GitHub</a>
        <a class="btn" id="openBtn" href="psychometric_irt_overview.html" target="_blank" rel="noopener">Fullscreen Chart ↗</a>
      </div>
    </header>

    <section class="kpis">{kpi_html}</section>

    <section class="grid">
      <div class="card">
        <h3>REST API Endpoints (X-API-Key Auth)</h3>
        <p><code>GET /health</code> — Liveness &amp; DB backend</p>
        <p><code>POST /v1/workspaces</code> — Tenant provisioning</p>
        <p><code>POST /v1/audits/survey</code> — Psychometrics + IRT + NLP</p>
        <p><code>POST /v1/simulations/uplift</code> — KM + T-Learner + ROI</p>
      </div>
      <div class="card">
        <h3>Persistence &amp; DevOps Stack</h3>
        <p>SQLAlchemy 2.x ORM (SQLite local, PostgreSQL-ready via <code>DATABASE_URL</code>) storing <code>Workspaces</code>, <code>AuditRuns</code>, and <code>ScoredCohorts</code>.</p>
        <p>Dockerfile, <code>docker-compose.yml</code>, GitHub Actions CI, and automated <code>pytest</code> unit + integration suites.</p>
      </div>
      <div class="card">
        <h3>Provenance &amp; Calibration</h3>
        <p>Bundled showcase metrics use deterministic synthetic data (<code>seed=42</code>) designed to mirror real enterprise workloads.</p>
        <p>CPU-only Python 3.12 execution — zero CUDA or GPU dependencies required.</p>
      </div>
    </section>

    <nav class="tabs">
      <button class="tab active" data-src="psychometric_irt_overview.html" data-label="Psychometrics & 2PL IRT">Psychometrics &amp; 2PL IRT</button>
      <button class="tab" data-src="nlp_friction_themes.html" data-label="NLP Friction Intelligence">NLP Friction Intelligence</button>
      <button class="tab" data-src="causal_uplift_roi.html" data-label="Causal Survival & Uplift ROI">Causal Survival &amp; Uplift ROI</button>
    </nav>

    <section class="viewer">
      <div class="vbar">
        <span id="vTitle">Active Module: <strong>Psychometrics &amp; 2PL IRT</strong></span>
        <a id="vLink" href="psychometric_irt_overview.html" target="_blank" rel="noopener">Open chart standalone ↗</a>
      </div>
      <iframe id="frame" src="psychometric_irt_overview.html" title="BehaviorOS Interactive Dashboard" loading="lazy"></iframe>
    </section>

    <footer>
      <span>Built by <strong>TanveerD1</strong> — Quantitative Behavioral Scientist &amp; Psychometric Data Engineer (SFU B.A. Psych · USIU-Africa B.Sc. Data Science)</span>
      <span><a href="https://github.com/TanveerD1/behavior-os-engine" target="_blank" rel="noopener">github.com/TanveerD1/behavior-os-engine</a></span>
    </footer>
  </div>
  <script>
    const tabs = document.querySelectorAll('.tab');
    const frame = document.getElementById('frame');
    const vTitle = document.getElementById('vTitle');
    const vLink = document.getElementById('vLink');
    const openBtn = document.getElementById('openBtn');
    tabs.forEach(t => t.addEventListener('click', () => {{
      tabs.forEach(b => b.classList.remove('active'));
      t.classList.add('active');
      frame.src = t.dataset.src;
      vLink.href = t.dataset.src;
      openBtn.href = t.dataset.src;
      vTitle.innerHTML = 'Active Module: <strong>' + t.dataset.label + '</strong>';
    }}));
  </script>
</body>
</html>
"""
    (DOCS_DIR / "index.html").write_text(page, encoding="utf-8")


def main() -> None:
    """Generate enterprise demo datasets, run all engines, and compile showcase artifacts."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    survey_df, item_cols, reverse_items, construct_map = generate_survey_data()
    text_df = generate_feedback_text()
    uplift_df = generate_uplift_cohort()

    survey_df.to_csv(DATA_DIR / "enterprise_survey.csv", index=False)
    text_df.to_csv(DATA_DIR / "enterprise_feedback_text.csv", index=False)
    uplift_df.to_csv(DATA_DIR / "enterprise_uplift_cohort.csv", index=False)

    psych_res = run_psychometric_audit(
        df=survey_df,
        item_columns=item_cols,
        reverse_items=reverse_items,
        construct_map=construct_map,
        run_irt=True,
    )
    nlp_res = extract_friction_themes(text_df["feedback_text"], n_topics=5)
    uplift_res = run_causal_uplift_simulation(df=uplift_df)

    _export_psychometric_charts(psych_res)
    _export_nlp_charts(nlp_res)
    _export_uplift_charts(uplift_res)

    pdf_path = compile_boardroom_memo_pdf(
        output_path=OUT_DIR / "BehaviorOS_Boardroom_Diagnostic_Memo.pdf",
        client_name="Acme Enterprise Demo",
        psychometric_summary=psych_res.summary,
        nlp_summary=nlp_res.summary,
        uplift_summary=uplift_res.summary,
        chart_paths=[
            OUT_DIR / "psychometric_irt_overview.png",
            OUT_DIR / "nlp_friction_themes.png",
            OUT_DIR / "causal_uplift_roi.png",
        ],
    )

    metrics = {
        "psychometrics": psych_res.summary,
        "nlp_friction": nlp_res.summary,
        "causal_uplift": uplift_res.summary,
    }
    (OUT_DIR / "showcase_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _build_docs_showcase(metrics)

    print(f"DEMO_OK pdf={pdf_path.name} ({pdf_path.stat().st_size} B)")
    print(f"PSYCH retained={psych_res.summary['retained_respondents']} alpha={psych_res.summary['mean_raw_alpha']:.3f}->{psych_res.summary['mean_clean_alpha']:.3f} kmo={psych_res.summary['efa']['kmo']:.3f}")
    print(f"NLP texts={nlp_res.summary['total_texts']} topics={nlp_res.summary['n_topics']} top={nlp_res.summary['top_theme']}")
    print(f"UPLIFT qini={uplift_res.summary['qini_coefficient']:.2f} opt_pct={uplift_res.summary['optimal_targeting_pct']}% profit=${uplift_res.summary['optimal_net_profit_usd']:,.2f} vs treat_all=${uplift_res.summary['treat_all_net_profit_usd']:,.2f}")


if __name__ == "__main__":
    main()
