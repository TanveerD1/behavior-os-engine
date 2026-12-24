"""BehaviorOS Engine — Multi-Tab Enterprise SaaS Frontend (Streamlit)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import select

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.config import get_settings
from backend.database import AuditRun, SessionLocal, ScoredCohort, init_db, seed_default_workspace
from backend.engines.causal_uplift_engine import run_causal_uplift_simulation
from backend.engines.nlp_friction_engine import extract_friction_themes
from backend.engines.psychometric_engine import run_psychometric_audit
from backend.engines.report_compiler import compile_boardroom_memo_pdf

st.set_page_config(
    page_title="BehaviorOS Engine | Enterprise Behavioral Intelligence",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp { background: #0b1120; color: #f1f5f9; }
      div[data-testid="metric-container"] {
        background: #111827; border: 1px solid #273449;
        border-radius: 10px; padding: 14px 16px;
      }
      .banner {
        padding: 16px 20px; border-radius: 12px;
        background: linear-gradient(120deg, #111827 0%, #1e293b 100%);
        border: 1px solid #273449; margin-bottom: 18px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _bootstrap_db() -> tuple[str, str, int, int]:
    init_db()
    with SessionLocal() as db:
        ws = seed_default_workspace(db)
        return ws.id, ws.name, ws.runs_used, ws.monthly_run_quota


def _load_demo_csv(filename: str) -> pd.DataFrame | None:
    path = Path(get_settings().data_dir) / filename
    return pd.read_csv(path) if path.exists() else None


def main() -> None:
    ws_id, ws_name, runs_used, quota = _bootstrap_db()

    st.markdown(
        f"""
        <div class="banner">
          <div style="font-size:12px;letter-spacing:0.08em;text-transform:uppercase;color:#38bdf8;font-weight:700;">
            BehaviorOS Engine · Enterprise SaaS Console
          </div>
          <div style="font-size:26px;font-weight:700;color:#fff;margin-top:2px;">
            Psychometrics, Friction NLP &amp; Causal Uplift Intelligence
          </div>
          <div style="font-size:13px;color:#94a3b8;margin-top:4px;">
            Active Workspace: <strong>{ws_name}</strong> · Quota Usage: {runs_used}/{quota} runs · CPU-Only Execution
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Workspace & API Controls")
        st.text_input("Workspace Name", value=ws_name, disabled=True)
        st.caption("API auth uses `X-API-Key` provisioned via `POST /v1/workspaces` or set via `DEFAULT_API_KEY` in `.env` / `st.secrets`.")
        st.metric("Monthly Quota Used", f"{runs_used} / {quota}")
        st.divider()
        st.caption("Synthetic demo datasets (`seed=42`) are bundled inside `data/` for 1-click verification.")

    tab_psych, tab_nlp, tab_uplift, tab_memo, tab_runs = st.tabs([
        "1. Psychometrics & 2PL IRT",
        "2. NLP Friction Themes",
        "3. Causal Uplift & ROI",
        "4. Boardroom PDF Memo",
        "5. Persisted Audit History",
    ])

    with tab_psych:
        st.subheader("Survey Sanitization, Cronbach's Alpha, EFA & 2PL IRT")
        uploaded = st.file_uploader("Upload Survey CSV (optional)", type=["csv"], key="psych_upload")
        if st.button("Run Psychometric & 2PL IRT Audit", type="primary", key="run_psych"):
            df_in = pd.read_csv(uploaded) if uploaded is not None else _load_demo_csv("enterprise_survey.csv")
            if df_in is None:
                st.error("Demo survey CSV not found. Run `data/generate_enterprise_demo.py`.")
            else:
                res = run_psychometric_audit(df=df_in, run_irt=True)
                st.session_state["psych_summary"] = res.summary
                st.session_state["psych_rel"] = res.reliability_table
                st.session_state["psych_irt"] = res.irt_parameters
                with SessionLocal() as db:
                    db.add(AuditRun(
                        workspace_id=ws_id,
                        run_type="survey_audit",
                        status="completed",
                        title="UI Psychometric & IRT Audit",
                        input_rows=int(len(df_in)),
                        summary_metrics={"psychometrics": res.summary},
                    ))
                    db.commit()
                st.success("Audit completed and persisted to SQLite database.")

        if "psych_summary" in st.session_state:
            s = st.session_state["psych_summary"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Retained Sample", f"{s['retained_respondents']:,}")
            c2.metric("Anomalies Removed", f"{s['removed_respondents']:,}", f"{s['removal_rate_pct']:.1f}%")
            c3.metric("Mean Alpha (Clean)", f"{s['mean_clean_alpha']:.3f}", f"{s['alpha_lift']:+.3f}")
            c4.metric("KMO Adequacy", f"{s['efa']['kmo']:.3f}")

            rel_df = st.session_state["psych_rel"]
            fig = go.Figure()
            fig.add_bar(name="Raw Alpha", x=rel_df["construct"], y=rel_df["raw_alpha"], marker_color="#64748b")
            fig.add_bar(name="Clean Alpha", x=rel_df["construct"], y=rel_df["clean_alpha"], marker_color="#38bdf8")
            fig.add_hline(y=0.70, line_dash="dash", line_color="#ef4444")
            fig.update_layout(barmode="group", template="plotly_dark", height=360, title="Construct Reliability")
            st.plotly_chart(fig, width="stretch")

            irt_df = st.session_state["psych_irt"]
            if irt_df is not None and not irt_df.empty:
                st.dataframe(irt_df, width="stretch")

    with tab_nlp:
        st.subheader("Unstructured Feedback Friction Extraction (TF-IDF + NMF)")
        n_topics = st.slider("Number of Latent Themes", min_value=3, max_value=8, value=5)
        if st.button("Extract Friction Themes", type="primary", key="run_nlp"):
            text_df = _load_demo_csv("enterprise_feedback_text.csv")
            if text_df is None:
                st.error("Demo feedback CSV not found.")
            else:
                res = extract_friction_themes(text_df["feedback_text"], n_topics=n_topics)
                st.session_state["nlp_summary"] = res.summary
                st.session_state["nlp_table"] = res.theme_table
                st.success(f"Coded {res.summary['total_texts']:,} records into {n_topics} themes.")

        if "nlp_table" in st.session_state:
            tt = st.session_state["nlp_table"]
            fig = px.bar(
                tt, x="share_pct", y="theme", orientation="h", color="mean_sentiment",
                color_continuous_scale="RdYlGn", template="plotly_dark",
                title="Friction Theme Share (%) & Mean Sentiment",
            )
            st.plotly_chart(fig, width="stretch")
            st.dataframe(tt, width="stretch")

    with tab_uplift:
        st.subheader("Kaplan-Meier Survival & LightGBM T-Learner Uplift Optimizer")
        col_a, col_b = st.columns(2)
        unit_cost = col_a.number_input("Intervention Cost (USD)", min_value=0.1, max_value=100.0, value=1.50, step=0.25)
        retain_val = col_b.number_input("Retention Value (USD)", min_value=1.0, max_value=1000.0, value=25.00, step=1.0)
        if st.button("Run Uplift & ROI Simulation", type="primary", key="run_uplift"):
            cohort_df = _load_demo_csv("enterprise_uplift_cohort.csv")
            if cohort_df is None:
                st.error("Demo uplift cohort CSV not found.")
            else:
                res = run_causal_uplift_simulation(
                    cohort_df, intervention_cost_usd=unit_cost, retention_value_usd=retain_val
                )
                st.session_state["uplift_summary"] = res.summary
                st.session_state["uplift_sweep"] = res.roi_sweep
                st.session_state["uplift_cohorts"] = res.cohort_table
                with SessionLocal() as db:
                    run = AuditRun(
                        workspace_id=ws_id,
                        run_type="uplift_simulation",
                        status="completed",
                        title="UI Uplift & ROI Simulation",
                        input_rows=int(len(cohort_df)),
                        summary_metrics=res.summary,
                    )
                    db.add(run)
                    db.flush()
                    for row in res.summary["cohorts"]:
                        db.add(ScoredCohort(
                            workspace_id=ws_id,
                            audit_run_id=run.id,
                            segment_name=str(row["segment_name"]),
                            user_count=int(row["user_count"]),
                            share_pct=float(row["share_pct"]),
                            mean_uplift=float(row["mean_uplift"]),
                            expected_incremental_saves=float(row["expected_incremental_saves"]),
                            recommended_action=str(row["recommended_action"]),
                        ))
                    db.commit()
                st.success("Simulation completed and scored cohorts saved to database.")

        if "uplift_summary" in st.session_state:
            u = st.session_state["uplift_summary"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Qini Coefficient", f"{u['qini_coefficient']:.2f}")
            m2.metric("Optimal Target Share", f"{u['optimal_targeting_pct']}%")
            m3.metric("Optimal Net Profit", f"${u['optimal_net_profit_usd']:,.2f}")
            m4.metric("Gain vs Treat-All", f"${u['profit_gain_vs_treat_all_usd']:+,.2f}")

            sweep = st.session_state["uplift_sweep"]
            fig = go.Figure()
            fig.add_scatter(x=sweep["pct_targeted"], y=sweep["net_profit_usd"], mode="lines+markers", name="Net Profit (USD)")
            fig.add_hline(y=u["treat_all_net_profit_usd"], line_dash="dash", line_color="#ef4444")
            fig.update_layout(template="plotly_dark", height=360, title="Net Policy Profit Curve")
            st.plotly_chart(fig, width="stretch")
            st.dataframe(st.session_state["uplift_cohorts"], width="stretch")

    with tab_memo:
        st.subheader("Compile Boardroom Diagnostic PDF Memo")
        client_label = st.text_input("Client / Report Title", value=ws_name)
        if st.button("Generate Boardroom PDF", type="primary", key="gen_pdf"):
            out_dir = Path(get_settings().artifacts_dir)
            pdf_file = out_dir / "BehaviorOS_Custom_Boardroom_Memo.pdf"
            compile_boardroom_memo_pdf(
                output_path=pdf_file,
                client_name=client_label,
                psychometric_summary=st.session_state.get("psych_summary"),
                nlp_summary=st.session_state.get("nlp_summary"),
                uplift_summary=st.session_state.get("uplift_summary"),
                chart_paths=[
                    out_dir / "psychometric_irt_overview.png",
                    out_dir / "nlp_friction_themes.png",
                    out_dir / "causal_uplift_roi.png",
                ],
            )
            st.download_button(
                label="Download PDF Diagnostic Memo",
                data=pdf_file.read_bytes(),
                file_name=pdf_file.name,
                mime="application/pdf",
            )
            st.success(f"Compiled {pdf_file.name} ({pdf_file.stat().st_size:,} bytes).")

    with tab_runs:
        st.subheader("Persisted Audit Runs (SQLAlchemy)")
        with SessionLocal() as db:
            runs = db.execute(select(AuditRun).order_by(AuditRun.created_at.desc()).limit(25)).scalars().all()
        if runs:
            rows = [
                {
                    "Run ID": r.id[:8],
                    "Type": r.run_type,
                    "Title": r.title,
                    "Status": r.status,
                    "Rows": r.input_rows,
                    "Created (UTC)": r.created_at.strftime("%Y-%m-%d %H:%M"),
                }
                for r in runs
            ]
            st.dataframe(pd.DataFrame(rows), width="stretch")
        else:
            st.info("No audit runs recorded yet. Trigger an audit or simulation tab to persist your first run.")


if __name__ == "__main__":
    main()
