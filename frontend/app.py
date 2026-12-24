"""BehaviorOS Engine - Multi-Tab Enterprise SaaS Frontend (Streamlit)."""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#38BDF8"
BG_CANVAS = "#0B0E14"
BG_SURFACE = "#121620"
BG_ELEVATED = "#181E2C"
BORDER_HAIRLINE = "#232B3D"
BORDER_STRONG = "#334155"
TEXT_PRIMARY = "#F1F5F9"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#7A869E"
COLOR_EMERALD = "#22C55E"
COLOR_AMBER = "#F59E0B"
COLOR_CRIMSON = "#EF4444"
COLOR_INDIGO = "#818CF8"

PLOTLY_CONFIG = {"displayModeBar": False}

BOS_ICON_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect x="3" y="3" width="18" height="18" rx="4" stroke="#38BDF8" stroke-width="1.75"/>'
    '<circle cx="8" cy="15.5" r="1.8" stroke="#38BDF8" stroke-width="1.6"/>'
    '<circle cx="12" cy="9" r="1.8" stroke="#22C55E" stroke-width="1.6"/>'
    '<circle cx="16.5" cy="14" r="1.8" stroke="#818CF8" stroke-width="1.6"/>'
    '<path d="M9.2 14.1L11.1 10.6M13.2 10.4L15.3 12.7" stroke="#94A3B8" stroke-width="1.35" stroke-linecap="round"/>'
    "</svg>"
)

SURVEY_EXPECTED = (
    "respondent_id, completion_seconds (optional), and numeric Likert-scale columns "
    "(e.g., TR_1, TR_2, TR_3, TR_4_R, US_1, ...)"
)
SURVEY_EXAMPLE = "RESP_0001, 238.1, 4, 4, 3, 2, 4   (ID, seconds, numeric ratings)"

NLP_EXPECTED = "feedback_text (column containing open-ended customer or user comments)"
NLP_EXAMPLE = 'FB_0001, "Heavy reports lag badly and the browser tab crashed during peak load."'

UPLIFT_EXPECTED = (
    "treatment (0 = control, 1 = offered perk/intervention), retained (0 = left, 1 = stayed), "
    "tenure_days (optional), friction_cohort (optional), plus numeric user features"
)
UPLIFT_EXAMPLE = "ACC_00001, 0.12, 1, 10, 44.4, 1, 1, Moderate Friction, 0, 1, 180.0"

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Fira+Sans:wght@400;500;600;700&display=swap');

:root {
    --bg-canvas: #0B0E14;
    --bg-surface: #121620;
    --bg-elevated: #181E2C;
    --border-hairline: #232B3D;
    --border-strong: #334155;
    --text-primary: #F1F5F9;
    --text-secondary: #94A3B8;
    --text-muted: #7A869E;
    --accent: #38BDF8;
    --emerald: #22C55E;
    --amber: #F59E0B;
    --crimson: #EF4444;
    --font-ui: 'Fira Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --font-mono: 'Fira Code', ui-monospace, SFMono-Regular, Menlo, monospace;
}

html, body, .stApp {
    background-color: var(--bg-canvas);
    color: var(--text-primary);
    font-family: var(--font-ui);
    caret-color: var(--accent);
}
.stApp > header {
    background-color: rgba(11, 14, 20, 0.88);
    border-bottom: 1px solid var(--border-hairline);
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1420px;
}

::selection { background: rgba(56, 189, 248, 0.28); color: #F8FAFC; }
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--bg-canvas); }
::-webkit-scrollbar-thumb { background: var(--border-hairline); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: var(--border-strong); }

*:focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px !important; }

h1, h2, h3, h4, .stMarkdown p, label { font-family: var(--font-ui); }
h2, h3 { color: var(--text-primary); font-weight: 600; letter-spacing: -0.015em; }
.stCaption, [data-testid="stCaptionContainer"] { color: var(--text-secondary) !important; }

section[data-testid="stSidebar"] {
    background-color: #0E121B;
    border-right: 1px solid var(--border-hairline);
}
section[data-testid="stSidebar"] hr { border-color: var(--border-hairline); }

/* Command Header */
.cmd-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.85rem;
}
.cmd-brand { display: flex; align-items: center; gap: 0.85rem; min-width: 0; }
.cmd-icon {
    width: 38px;
    height: 38px;
    border-radius: 8px;
    background-color: var(--bg-elevated);
    border: 1px solid var(--border-hairline);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.cmd-title {
    margin: 0;
    padding: 0;
    font-family: var(--font-ui);
    font-size: 1.38rem;
    font-weight: 600;
    line-height: 1.2;
    letter-spacing: -0.02em;
    color: var(--text-primary);
}
.cmd-subtitle {
    margin: 0.18rem 0 0 0;
    font-family: var(--font-ui);
    font-size: 0.86rem;
    line-height: 1.35;
    color: var(--text-secondary);
}
.status-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.3rem 0.7rem;
    border-radius: 6px;
    background-color: var(--bg-elevated);
    border: 1px solid var(--border-hairline);
    font-family: var(--font-mono);
    font-size: 0.74rem;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
    color: var(--text-secondary);
    white-space: nowrap;
    flex-shrink: 0;
}
.status-dot { width: 7px; height: 7px; border-radius: 999px; background-color: var(--emerald); }

/* 3-Column Plain-English Guide Banner */
.guide-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    overflow: hidden;
    margin: 0 0 1.05rem 0;
}
.guide-cell {
    padding: 0.85rem 1.05rem;
    border-right: 1px solid var(--border-hairline);
    min-width: 0;
}
.guide-cell:last-child { border-right: none; }
.guide-heading {
    font-family: var(--font-ui);
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--accent);
    margin-bottom: 0.32rem;
}
.guide-text {
    font-family: var(--font-ui);
    font-size: 0.83rem;
    line-height: 1.48;
    color: var(--text-primary);
}
.guide-text strong { color: var(--text-primary); font-weight: 600; }
.guide-note { margin-top: 0.28rem; font-family: var(--font-ui); font-size: 0.78rem; color: var(--text-secondary); }

/* KPI strip */
.kpi-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    overflow: hidden;
    margin: 0.5rem 0 1.05rem 0;
}
.kpi-cell {
    padding: 0.85rem 1.05rem;
    border-right: 1px solid var(--border-hairline);
    min-width: 0;
}
.kpi-cell:last-child { border-right: none; }
.kpi-label {
    font-family: var(--font-ui);
    font-size: 0.72rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    margin-bottom: 0.3rem;
}
.kpi-value {
    font-family: var(--font-mono);
    font-size: 1.48rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
    color: var(--text-primary);
}
.kpi-sub {
    font-family: var(--font-mono);
    font-size: 0.73rem;
    font-variant-numeric: tabular-nums;
    margin-top: 0.22rem;
    color: var(--text-muted);
}
.kpi-sub.good { color: var(--emerald); }
.kpi-sub.warn { color: var(--amber); }
.kpi-sub.bad  { color: var(--crimson); }
.kpi-sub.info { color: var(--accent); }
.kpi-desc {
    font-family: var(--font-ui);
    font-size: 0.74rem;
    line-height: 1.38;
    color: var(--text-secondary);
    margin-top: 0.35rem;
}

/* Chart Action Callout Box */
.sl-callout {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 0.78rem 1.0rem;
    margin: 0.45rem 0 1.05rem 0;
}
.sl-callout-title {
    font-family: var(--font-ui);
    font-size: 0.73rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--accent);
    margin-bottom: 0.25rem;
}
.sl-callout-body {
    font-family: var(--font-ui);
    font-size: 0.84rem;
    line-height: 1.48;
    color: var(--text-primary);
}
.sl-callout-body strong { font-weight: 600; color: var(--text-primary); }

.source-note {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.75rem;
    font-variant-numeric: tabular-nums;
    color: var(--text-secondary);
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    padding: 0.22rem 0.6rem;
    margin-bottom: 0.45rem;
}

/* Glossary */
.glossary-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.65rem;
}
.glossary-item {
    background-color: var(--bg-elevated);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 0.65rem 0.85rem;
}
.glossary-term { font-family: var(--font-ui); font-size: 0.84rem; font-weight: 600; color: var(--accent); margin-bottom: 0.2rem; }
.glossary-def { font-family: var(--font-ui); font-size: 0.81rem; line-height: 1.44; color: var(--text-secondary); }

@media (max-width: 900px) {
    .cmd-header { flex-direction: column; align-items: flex-start; }
    .guide-grid { grid-template-columns: 1fr; }
    .guide-cell { border-right: none; border-bottom: 1px solid var(--border-hairline); }
    .guide-cell:last-child { border-bottom: none; }
    .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .kpi-cell { border-bottom: 1px solid var(--border-hairline); }
    .glossary-grid { grid-template-columns: 1fr; }
}

div[data-testid="stMetric"] {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 0.75rem 0.95rem;
}
div[data-testid="stMetricLabel"] p {
    font-family: var(--font-ui) !important;
    font-size: 0.72rem !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-secondary) !important;
}
div[data-testid="stMetricValue"] {
    font-family: var(--font-mono) !important;
    font-size: 1.3rem !important;
    font-weight: 600 !important;
    font-variant-numeric: tabular-nums !important;
    color: var(--text-primary) !important;
}
div[data-testid="stPlotlyChart"] {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    padding: 0.35rem 0.45rem;
}
div[data-testid="stExpander"] details {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
}
div[data-testid="stExpander"] summary { font-family: var(--font-ui); font-weight: 600; color: var(--text-primary); }
div[data-testid="stFileUploaderDropzone"] {
    background-color: var(--bg-surface);
    border: 1px dashed var(--border-strong);
    border-radius: 10px;
}
button[data-baseweb="tab"] {
    font-family: var(--font-ui) !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    padding: 0.55rem 0.9rem !important;
}
button[data-baseweb="tab"][aria-selected="true"] { color: var(--text-primary) !important; font-weight: 600 !important; }
div[data-baseweb="tab-list"] { border-bottom: 1px solid var(--border-hairline) !important; gap: 0.3rem; }
div[data-baseweb="tab-highlight"] { background-color: var(--accent) !important; height: 2px !important; }
button[kind="primary"] {
    background-color: var(--accent) !important;
    color: #081018 !important;
    border: 1px solid var(--accent) !important;
    font-family: var(--font-ui) !important;
    font-weight: 600 !important;
    border-radius: 7px !important;
}
button[kind="primary"]:hover { opacity: 0.92; }
button[kind="secondary"] {
    background-color: var(--bg-elevated) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-hairline) !important;
    font-family: var(--font-ui) !important;
    font-weight: 500 !important;
    border-radius: 7px !important;
}
button[kind="secondary"]:hover { border-color: var(--border-strong) !important; }
div[data-testid="stDataFrame"] { border: 1px solid var(--border-hairline); border-radius: 8px; overflow: hidden; }
div[data-testid="stAlert"] {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _style_plotly_fig(
    fig: go.Figure,
    title: Optional[str] = None,
    height: int = 360,
    show_legend: bool = True,
) -> go.Figure:
    """Apply unified dark obsidian styling across all BehaviorOS Plotly charts."""
    layout_kwargs: Dict[str, object] = dict(
        height=height,
        paper_bgcolor=BG_SURFACE,
        plot_bgcolor=BG_SURFACE,
        font=dict(family="Fira Sans, sans-serif", color=TEXT_PRIMARY, size=12),
        hoverlabel=dict(
            bgcolor=BG_ELEVATED,
            bordercolor=BORDER_STRONG,
            font=dict(family="Fira Code, monospace", color=TEXT_PRIMARY, size=11),
        ),
        showlegend=show_legend,
        margin=dict(l=52, r=24, t=52 if title else 24, b=46),
        xaxis=dict(
            gridcolor=BORDER_HAIRLINE,
            linecolor=BORDER_HAIRLINE,
            zerolinecolor=BORDER_HAIRLINE,
            tickfont=dict(family="Fira Code, monospace", size=11, color=TEXT_SECONDARY),
            title_font=dict(family="Fira Sans, sans-serif", size=12, color=TEXT_SECONDARY),
        ),
        yaxis=dict(
            gridcolor=BORDER_HAIRLINE,
            linecolor=BORDER_HAIRLINE,
            zerolinecolor=BORDER_HAIRLINE,
            tickfont=dict(family="Fira Code, monospace", size=11, color=TEXT_SECONDARY),
            title_font=dict(family="Fira Sans, sans-serif", size=12, color=TEXT_SECONDARY),
        ),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(family="Fira Sans, sans-serif", size=14, color=TEXT_PRIMARY),
            x=0.01,
            xanchor="left",
        )
    fig.update_layout(**layout_kwargs)
    return fig


def _render_guide_banner() -> None:
    """Render the plain-English 3-column guide banner directly below the header."""
    st.markdown(
        '<div class="guide-grid">'
        '<div class="guide-cell">'
        '<div class="guide-heading">What Problem This Solves</div>'
        '<div class="guide-text">Combines three critical diagnostics in one workspace: cleaning unreliable survey scores, turning raw user complaints into ranked themes, and deciding which customers are actually worth paying to retain.</div>'
        "</div>"
        '<div class="guide-cell">'
        '<div class="guide-heading">What Data Goes In</div>'
        '<div class="guide-text">Optional CSV/Excel uploads per tab: <strong>survey ratings</strong> (Tab 1), <strong>customer comments</strong> (Tab 2), and <strong>experiment cohort outcomes</strong> (Tab 3).</div>'
        '<div class="guide-note">All 3 realistic enterprise demo datasets are pre-loaded and calculated on arrival.</div>'
        "</div>"
        '<div class="guide-cell">'
        '<div class="guide-heading">What You Get Out</div>'
        '<div class="guide-text">Validated survey reliability + question quality, top friction complaints with sentiment, a profit-maximizing <strong>targeting list</strong>, and a downloadable <strong>Boardroom PDF Memo</strong>.</div>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_chart_callout(title: str, shows: str, action: str) -> None:
    """Render a full-1px-bordered dark slate callout explaining a chart and next action."""
    st.markdown(
        '<div class="sl-callout">'
        f'<div class="sl-callout-title">{html.escape(title)}</div>'
        '<div class="sl-callout-body">'
        f'<strong>What it shows:</strong> {html.escape(shows)} '
        f'<strong>What to do:</strong> {html.escape(action)}'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_kpi_strip(items: Sequence[Tuple[str, str, str, str, str]]) -> None:
    """Render a cohesive hairline-ruled KPI telemetry strip with plain-English notes."""
    cells: List[str] = []
    for label, value, sub_text, sub_tone, plain_desc in items:
        sub_cls = f"kpi-sub {sub_tone}".strip()
        sub_html = f'<div class="{sub_cls}">{html.escape(sub_text)}</div>' if sub_text else ""
        desc_html = f'<div class="kpi-desc">{html.escape(plain_desc)}</div>' if plain_desc else ""
        cells.append(
            '<div class="kpi-cell">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(value)}</div>'
            f"{sub_html}"
            f"{desc_html}"
            "</div>"
        )
    st.markdown(f'<div class="kpi-strip">{"".join(cells)}</div>', unsafe_allow_html=True)


def _bootstrap_db() -> tuple[str, str, int, int]:
    init_db()
    with SessionLocal() as db:
        ws = seed_default_workspace(db)
        return ws.id, ws.name, ws.runs_used, ws.monthly_run_quota


def _load_demo_csv(filename: str) -> pd.DataFrame | None:
    path = Path(get_settings().data_dir) / filename
    return pd.read_csv(path) if path.exists() else None


def _read_tabular_upload(uploaded_file, expected: str, example: str) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Safely read CSV or Excel upload with zero raw tracebacks."""
    name = str(uploaded_file.name).lower()
    try:
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)
        else:
            return None, (
                f"Unsupported file type '{uploaded_file.name}'. Upload a .csv, .xlsx, or .xls file.\n\n"
                f"Expected columns: {expected}\nExample row: {example}"
            )
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        return None, (
            "Could not parse the uploaded file. Please re-save it as a clean UTF-8 CSV and try again.\n\n"
            f"Expected columns: {expected}\nExample row: {example}"
        )
    except Exception:
        return None, (
            f"Unable to open '{uploaded_file.name}'. Confirm it is a valid, unencrypted spreadsheet.\n\n"
            f"Expected columns: {expected}\nExample row: {example}"
        )
    if df.empty:
        return None, (
            "The uploaded file contains 0 data rows.\n\n"
            f"Expected columns: {expected}\nExample row: {example}"
        )
    return df, None


def _validate_survey_df(df: pd.DataFrame) -> Optional[str]:
    if len(df) < 30:
        return (
            f"Found only {len(df)} row(s). Survey audits require at least 30 rows.\n\n"
            f"Expected columns: {SURVEY_EXPECTED}\nExample row: {SURVEY_EXAMPLE}"
        )
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric_cols) < 4:
        return (
            "Found fewer than 4 numeric columns. Rating-scale answers must be numeric (e.g., 1 to 5).\n\n"
            f"Expected columns: {SURVEY_EXPECTED}\nExample row: {SURVEY_EXAMPLE}"
        )
    return None


def _validate_nlp_df(df: pd.DataFrame) -> Optional[str]:
    if "feedback_text" not in df.columns:
        return (
            f"Missing required column 'feedback_text'. Found columns: {', '.join(map(str, df.columns[:10]))}.\n\n"
            f"Expected columns: {NLP_EXPECTED}\nExample row: {NLP_EXAMPLE}"
        )
    non_empty = df["feedback_text"].dropna().astype(str).str.strip()
    if (non_empty != "").sum() < 6:
        return (
            "Need at least 6 non-empty comments in 'feedback_text' to extract themes.\n\n"
            f"Expected columns: {NLP_EXPECTED}\nExample row: {NLP_EXAMPLE}"
        )
    return None


def _validate_uplift_df(df: pd.DataFrame) -> Optional[str]:
    missing = {"treatment", "retained"} - set(df.columns)
    if missing:
        return (
            f"Missing required column(s): {', '.join(sorted(missing))}.\n\n"
            f"Expected columns: {UPLIFT_EXPECTED}\nExample row: {UPLIFT_EXAMPLE}"
        )
    if len(df) < 100:
        return (
            f"Found only {len(df)} row(s). Causal uplift modeling requires at least 100 rows.\n\n"
            f"Expected columns: {UPLIFT_EXPECTED}\nExample row: {UPLIFT_EXAMPLE}"
        )
    for col in ("treatment", "retained"):
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if vals.nunique() < 2:
            return (
                f"Column '{col}' must be numeric and contain both 0 and 1 values.\n\n"
                f"Expected columns: {UPLIFT_EXPECTED}\nExample row: {UPLIFT_EXAMPLE}"
            )
    return None


def _run_and_store_psych(df_in: pd.DataFrame, persist: bool, ws_id: str) -> None:
    res = run_psychometric_audit(df=df_in, run_irt=True)
    st.session_state["psych_summary"] = res.summary
    st.session_state["psych_rel"] = res.reliability_table
    st.session_state["psych_irt"] = res.irt_parameters
    st.session_state["psych_rows"] = len(df_in)
    if persist:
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


def _run_and_store_nlp(text_df: pd.DataFrame, n_topics: int) -> None:
    res = extract_friction_themes(text_df["feedback_text"], n_topics=n_topics)
    st.session_state["nlp_summary"] = res.summary
    st.session_state["nlp_table"] = res.theme_table
    st.session_state["nlp_rows"] = len(text_df)


def _run_and_store_uplift(
    cohort_df: pd.DataFrame,
    unit_cost: float,
    retain_val: float,
    persist: bool,
    ws_id: str,
) -> None:
    res = run_causal_uplift_simulation(
        cohort_df,
        intervention_cost_usd=unit_cost,
        retention_value_usd=retain_val,
    )
    st.session_state["uplift_summary"] = res.summary
    st.session_state["uplift_sweep"] = res.roi_sweep
    st.session_state["uplift_qini"] = res.qini_curve
    st.session_state["uplift_survival"] = res.survival_curves
    st.session_state["uplift_cohorts"] = res.cohort_table
    st.session_state["uplift_rows"] = len(cohort_df)
    if persist:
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


def _bootstrap_demo_analyses(ws_id: str) -> None:
    """Auto-load and compute all 3 demo engines once per session (without spamming DB)."""
    if st.session_state.get("bos_demo_bootstrapped"):
        return
    survey_df = _load_demo_csv("enterprise_survey.csv")
    if survey_df is not None and "psych_summary" not in st.session_state:
        _run_and_store_psych(survey_df, persist=False, ws_id=ws_id)
        st.session_state["psych_source"] = "demo"
    text_df = _load_demo_csv("enterprise_feedback_text.csv")
    if text_df is not None and "nlp_table" not in st.session_state:
        _run_and_store_nlp(text_df, n_topics=5)
        st.session_state["nlp_source"] = "demo"
    cohort_df = _load_demo_csv("enterprise_uplift_cohort.csv")
    if cohort_df is not None and "uplift_summary" not in st.session_state:
        _run_and_store_uplift(cohort_df, unit_cost=1.50, retain_val=25.00, persist=False, ws_id=ws_id)
        st.session_state["uplift_source"] = "demo"
    st.session_state["bos_demo_bootstrapped"] = True


def _render_glossary() -> None:
    """Render the expandable plain-English glossary at the bottom of the app."""
    terms = [
        ("Cronbach's Alpha", "A 0-to-1 reliability score checking whether questions inside the same topic agree with each other. 0.70+ is dependable; 0.80+ is strong; below 0.60 means fix weak wording."),
        ("KMO (Sampling Adequacy)", "A 0-to-1 score showing whether your survey has enough shared structure to group questions into themes. 0.80+ is strong; below 0.60 means weak grouping signal."),
        ("EFA / Factor Loading", "Exploratory Factor Analysis groups related questions automatically. A factor loading near 0.60+ means the question belongs strongly to one topic."),
        ("Speeder & Straight-Liner", "Low-effort survey responders removed before scoring: speeders rush through faster than human reading time; straight-liners click nearly the exact same rating on every row."),
        ("Reverse-Coded Item (_R)", "A negatively worded question included to catch inattentive clicks. Scores are flipped automatically before computing reliability."),
        ("2PL IRT (Item Response Theory)", "Rates each question individually on two traits: Discrimination (a) = how sharply it separates strong vs. weak respondents (higher is better, 1.0+ is good); Difficulty (b) = how hard it is to agree with."),
        ("TF-IDF & NMF (Topic Modeling)", "CPU-only text mining that weighs distinctive words (TF-IDF) and groups customer comments into clean recurring complaint themes (NMF) without calling external AI APIs."),
        ("Sentiment Polarity", "A -1.0 (very negative) to +1.0 (very positive) mood score inferred from positive vs. friction words in each comment."),
        ("Kaplan-Meier Survival Curve", "Shows the percentage of customers staying active over time for each friction cohort. Higher, flatter lines mean healthier retention."),
        ("T-Learner Uplift", "Trains two separate models — one on users who received an offer and one on users who did not — then subtracts them to estimate the true causal lift of reaching out."),
        ("Qini Coefficient", "Measures how much better uplift targeting is than picking users randomly. Positive and higher is better; 0 or negative means the model is no better than guessing."),
        ("Persuadables", "Users who are likely to stay ONLY if you send them an offer or support nudge. Spend your retention budget here first."),
        ("Sure Things", "Loyal users who will stay even without any offer. Sending discounts here wastes margin."),
        ("Lost Causes", "Users who will leave even if you intervene. Avoid spending expensive offers on this group."),
        ("Sleeping Dogs", "Users who actually react badly to outreach (negative uplift — e.g., reminding them to cancel). Do NOT message this group."),
        ("Treat-All Baseline", "Profit you would earn (or lose) if you blindly sent the offer to 100% of customers instead of targeting Persuadables."),
    ]
    cards = "".join(
        '<div class="glossary-item">'
        f'<div class="glossary-term">{html.escape(term)}</div>'
        f'<div class="glossary-def">{html.escape(defn)}</div>'
        "</div>"
        for term, defn in terms
    )
    with st.expander("Plain-English Glossary (Zero Math Required)"):
        st.caption("Plain-English definitions for every statistical, text-mining, and causal ROI term used across all tabs.")
        st.markdown(f'<div class="glossary-grid">{cards}</div>', unsafe_allow_html=True)


def main() -> None:
    ws_id, ws_name, runs_used, quota = _bootstrap_db()
    _bootstrap_demo_analyses(ws_id)

    with st.sidebar:
        st.markdown("### BehaviorOS Engine")
        st.caption("Unified console for survey quality, feedback themes, and retention ROI targeting.")
        st.text_input(
            "Workspace Name",
            value=ws_name,
            disabled=True,
            help="Active tenant workspace loaded from the local SQLAlchemy database.",
        )
        st.caption("All runs saved from the 'Run' buttons are tagged to this workspace.")

        st.metric(
            "Monthly Quota Used",
            f"{runs_used} / {quota}",
            help="Tracks completed API/persisted audit runs against your workspace's monthly allowance.",
        )
        st.caption("Demo previews in memory do not consume your monthly quota.")

        st.divider()
        if st.button(
            "Reload All Demo Datasets",
            type="secondary",
            width="stretch",
            help="Resets all three tabs to the bundled synthetic enterprise datasets and re-computes every chart.",
        ):
            for k in (
                "bos_demo_bootstrapped", "psych_summary", "psych_rel", "psych_irt", "psych_source",
                "nlp_summary", "nlp_table", "nlp_source",
                "uplift_summary", "uplift_sweep", "uplift_qini", "uplift_survival", "uplift_cohorts", "uplift_source",
            ):
                st.session_state.pop(k, None)
            _bootstrap_demo_analyses(ws_id)
            st.success("Reloaded all three demo datasets.")
        st.caption("Restores bundled sample CSVs across Tabs 1-3.")

        st.divider()
        st.caption(
            "Programmatic API access uses server-configured `X-API-Key` credentials managed via "
            "environment variables or `st.secrets` — never stored in client code."
        )

    header_html = (
        '<div class="cmd-header">'
        '<div class="cmd-brand">'
        f'<div class="cmd-icon">{BOS_ICON_SVG}</div>'
        '<div>'
        '<h1 class="cmd-title">BehaviorOS Engine</h1>'
        '<p class="cmd-subtitle">Clean noisy surveys, rank customer pain points, and target retention offers where they actually pay off.</p>'
        "</div>"
        "</div>"
        f'<div class="status-chip"><span class="status-dot"></span>WORKSPACE: {html.escape(ws_name.upper())} &middot; CPU-ONLY</div>'
        "</div>"
    )
    st.markdown(header_html, unsafe_allow_html=True)

    _render_guide_banner()

    tab_psych, tab_nlp, tab_uplift, tab_memo, tab_runs = st.tabs([
        "1. Psychometrics & 2PL IRT",
        "2. NLP Friction Themes",
        "3. Causal Uplift & ROI",
        "4. Boardroom PDF Memo",
        "5. Persisted Audit History",
    ])

    # ── TAB 1: PSYCHOMETRICS & 2PL IRT ────────────────────────────────────────
    with tab_psych:
        st.subheader("Survey Sanitization, Reliability & 2PL IRT Question Quality")
        src_p = "Built-in Demo Survey (1,500 rows)" if st.session_state.get("psych_source") == "demo" else f"Custom Upload ({st.session_state.get('psych_rows', 0):,} rows)"
        st.markdown(f'<div class="source-note">ACTIVE DATA: {html.escape(src_p)}</div>', unsafe_allow_html=True)

        uploaded_p = st.file_uploader(
            "Upload Survey CSV or Excel (optional — demo is already loaded)",
            type=["csv", "xlsx", "xls"],
            key="psych_upload",
            help=f"Required: {SURVEY_EXPECTED}",
        )
        st.caption("Upload a survey file to audit your own responses, or keep the pre-loaded demo to inspect outputs.")

        if st.button(
            "Run & Save Psychometric Audit",
            type="primary",
            key="run_psych",
            help="Re-runs screening, reliability, EFA, and 2PL IRT and saves an audit snapshot to Tab 5.",
        ):
            if uploaded_p is not None:
                df_in, read_err = _read_tabular_upload(uploaded_p, SURVEY_EXPECTED, SURVEY_EXAMPLE)
                if read_err is not None:
                    st.error(read_err)
                    df_in = None
                else:
                    val_err = _validate_survey_df(df_in)
                    if val_err is not None:
                        st.error(val_err)
                        df_in = None
            else:
                df_in = _load_demo_csv("enterprise_survey.csv")
                if df_in is None:
                    st.error("Demo survey CSV not found in `data/`. Run `data/generate_enterprise_demo.py`.")

            if df_in is not None:
                try:
                    with st.spinner("Auditing survey responses and fitting 2PL IRT model..."):
                        _run_and_store_psych(df_in, persist=True, ws_id=ws_id)
                        st.session_state["psych_source"] = "custom" if uploaded_p is not None else "demo"
                    st.success("Audit completed and saved to Persisted Audit History (Tab 5).")
                except Exception as exc:
                    st.error(
                        f"Survey audit could not finish with this file ({exc}).\n\n"
                        f"Expected columns: {SURVEY_EXPECTED}\nExample row: {SURVEY_EXAMPLE}"
                    )

        if "psych_summary" in st.session_state:
            s = st.session_state["psych_summary"]
            _render_kpi_strip([
                (
                    "Retained Sample",
                    f"{s['retained_respondents']:,}",
                    "trustworthy rows",
                    "good",
                    "Responses kept after removing rushers and straight-liners.",
                ),
                (
                    "Anomalies Removed",
                    f"{s['removed_respondents']:,}",
                    f"{s['removal_rate_pct']:.1f}% removed",
                    "warn" if s["removal_rate_pct"] > 15 else "good",
                    "Low-effort clicks dropped. Typical clean rate removes 5-20%.",
                ),
                (
                    "Mean Alpha (Clean)",
                    f"{s['mean_clean_alpha']:.3f}",
                    f"{s['alpha_lift']:+.3f} vs raw",
                    "good" if s["mean_clean_alpha"] >= 0.70 else "warn",
                    "Average topic consistency score. Good: >= 0.70 (0.80+ is strong).",
                ),
                (
                    "KMO Adequacy",
                    f"{s['efa']['kmo']:.3f}",
                    "grouping signal",
                    "good" if s["efa"]["kmo"] >= 0.80 else "warn",
                    "Check on whether questions group cleanly. Good: >= 0.80; red flag: < 0.60.",
                ),
            ])

            rel_df = st.session_state["psych_rel"]
            c_left, c_right = st.columns([1.05, 1.0])
            with c_left:
                fig_rel = go.Figure()
                fig_rel.add_bar(name="Raw Alpha", x=rel_df["construct"], y=rel_df["raw_alpha"], marker_color="#475569")
                fig_rel.add_bar(name="Clean Alpha", x=rel_df["construct"], y=rel_df["clean_alpha"], marker_color=ACCENT)
                fig_rel.add_hline(
                    y=0.70,
                    line_dash="dash",
                    line_color=COLOR_CRIMSON,
                    annotation_text="Minimum target (0.70)",
                    annotation_font=dict(family="Fira Code, monospace", size=10, color=COLOR_CRIMSON),
                )
                fig_rel.update_layout(barmode="group")
                _style_plotly_fig(fig_rel, title="Construct Reliability (Before vs. After Cleaning)", height=360, show_legend=True)
                st.plotly_chart(fig_rel, width="stretch", config=PLOTLY_CONFIG)
                _render_chart_callout(
                    "What This Chart Shows & What To Do",
                    "Compares each topic's consistency score before (slate) and after (blue) removing bad respondents. The dashed red line at 0.70 is the minimum bar for dependable reporting.",
                    "Any topic whose blue bar clears 0.70 is ready for executive slides. Topics stuck below 0.70 need weak questions rewritten before your next wave.",
                )

            with c_right:
                irt_df = st.session_state.get("psych_irt")
                if irt_df is not None and not irt_df.empty:
                    fig_irt = px.scatter(
                        irt_df,
                        x="difficulty_b",
                        y="discrimination_a",
                        text="item",
                        color="peak_info",
                        color_continuous_scale=[[0.0, "#334155"], [0.5, ACCENT], [1.0, COLOR_EMERALD]],
                        labels={
                            "difficulty_b": "Difficulty (b): Harder to Agree ->",
                            "discrimination_a": "Discrimination (a): Sharper Signal ->",
                            "peak_info": "Info",
                        },
                    )
                    fig_irt.update_traces(textposition="top center", marker=dict(size=10))
                    fig_irt.add_hline(y=1.0, line_dash="dash", line_color=COLOR_AMBER)
                    _style_plotly_fig(fig_irt, title="2PL IRT Question Quality Map (Signal vs. Difficulty)", height=360, show_legend=False)
                    st.plotly_chart(fig_irt, width="stretch", config=PLOTLY_CONFIG)
                    _render_chart_callout(
                        "What This 2PL IRT Map Shows & What To Do",
                        "Plots how strongly each question separates satisfied vs. unhappy people (height) against how hard it is to earn a high rating (left = easy, right = hard).",
                        "Keep questions sitting above the amber line (Discrimination > 1.0). Consider rewriting items stuck near the bottom — they do not tell you much about respondent differences.",
                    )

            irt_df = st.session_state.get("psych_irt")
            if irt_df is not None and not irt_df.empty:
                st.dataframe(irt_df, width="stretch", hide_index=True)

    # ── TAB 2: NLP FRICTION THEMES ────────────────────────────────────────────
    with tab_nlp:
        st.subheader("Unstructured Feedback Friction Extraction (TF-IDF + NMF)")
        src_n = "Built-in Demo Feedback (1,200 comments)" if st.session_state.get("nlp_source") == "demo" else f"Custom Upload ({st.session_state.get('nlp_rows', 0):,} comments)"
        st.markdown(f'<div class="source-note">ACTIVE DATA: {html.escape(src_n)}</div>', unsafe_allow_html=True)

        uploaded_n = st.file_uploader(
            "Upload Feedback CSV or Excel (optional — demo is already loaded)",
            type=["csv", "xlsx", "xls"],
            key="nlp_upload",
            help=f"Required: {NLP_EXPECTED}",
        )
        st.caption("Must include a 'feedback_text' column containing open-ended customer comments.")

        n_topics = st.slider(
            "Number of Latent Themes",
            min_value=3,
            max_value=8,
            value=5,
            help="How many distinct recurring complaint or praise buckets the engine splits comments into.",
        )
        st.caption("Move left (3-4) for broad executive buckets; move right (6-8) for granular root-cause topics.")

        if st.button(
            "Extract Friction Themes",
            type="primary",
            key="run_nlp",
            help="Runs local TF-IDF + NMF clustering and updates the ranked complaint chart and table.",
        ):
            if uploaded_n is not None:
                text_df, read_err = _read_tabular_upload(uploaded_n, NLP_EXPECTED, NLP_EXAMPLE)
                if read_err is not None:
                    st.error(read_err)
                    text_df = None
                else:
                    val_err = _validate_nlp_df(text_df)
                    if val_err is not None:
                        st.error(val_err)
                        text_df = None
            else:
                text_df = _load_demo_csv("enterprise_feedback_text.csv")
                if text_df is None:
                    st.error("Demo feedback CSV not found in `data/`. Run `data/generate_enterprise_demo.py`.")

            if text_df is not None:
                try:
                    with st.spinner("Clustering comments into friction themes..."):
                        _run_and_store_nlp(text_df, n_topics=n_topics)
                        st.session_state["nlp_source"] = "custom" if uploaded_n is not None else "demo"
                    st.success(f"Coded {st.session_state['nlp_summary']['total_texts']:,} records into {n_topics} themes.")
                except Exception as exc:
                    st.error(
                        f"Could not extract themes ({exc}).\n\n"
                        f"Expected columns: {NLP_EXPECTED}\nExample row: {NLP_EXAMPLE}"
                    )

        if "nlp_summary" in st.session_state and "nlp_table" in st.session_state:
            ns = st.session_state["nlp_summary"]
            tt = st.session_state["nlp_table"]
            sent_val = float(ns["overall_mean_sentiment"])
            _render_kpi_strip([
                (
                    "Comments Coded",
                    f"{ns['total_texts']:,}",
                    f"{ns['n_topics']} themes",
                    "info",
                    "Total non-empty written comments automatically sorted into topics.",
                ),
                (
                    "#1 Friction Theme",
                    str(ns["top_theme"])[:18],
                    "largest share",
                    "warn",
                    "Most frequently mentioned topic — fix this first to impact the most users.",
                ),
                (
                    "Mean Sentiment",
                    f"{sent_val:+.2f}",
                    "-1 neg to +1 pos",
                    "good" if sent_val >= 0.10 else ("bad" if sent_val < -0.15 else "warn"),
                    "Average mood across comments. Above +0.10 is positive; below -0.15 signals frustration.",
                ),
                (
                    "Signal Captured (SVD)",
                    f"{ns['svd_variance_explained_pct']:.1f}%",
                    "topic coverage",
                    "",
                    "Share of text pattern explained by these themes. Higher means cleaner grouping.",
                ),
            ])

            fig_nlp = px.bar(
                tt.sort_values("share_pct", ascending=True),
                x="share_pct",
                y="theme",
                orientation="h",
                color="mean_sentiment",
                color_continuous_scale="RdYlGn",
                range_color=[-1.0, 1.0],
                labels={"share_pct": "Share of Comments (%)", "theme": "Theme", "mean_sentiment": "Sentiment"},
            )
            _style_plotly_fig(fig_nlp, title="Friction Theme Share (%) & Mean Sentiment", height=370, show_legend=False)
            st.plotly_chart(fig_nlp, width="stretch", config=PLOTLY_CONFIG)
            _render_chart_callout(
                "What This Chart Shows & What To Do",
                "Bar length shows how often customers mention each topic. Color shows mood: red bars are painful complaints, while green bars are praised strengths.",
                "Prioritize the longest red bar first — it combines the highest customer volume with the sharpest frustration.",
            )
            st.dataframe(tt, width="stretch", hide_index=True)

    # ── TAB 3: CAUSAL UPLIFT & ROI ────────────────────────────────────────────
    with tab_uplift:
        st.subheader("Kaplan-Meier Survival & LightGBM T-Learner Uplift Optimizer")
        src_u = "Built-in Demo Cohort (4,000 accounts)" if st.session_state.get("uplift_source") == "demo" else f"Custom Upload ({st.session_state.get('uplift_rows', 0):,} accounts)"
        st.markdown(f'<div class="source-note">ACTIVE DATA: {html.escape(src_u)}</div>', unsafe_allow_html=True)

        uploaded_u = st.file_uploader(
            "Upload Experiment Cohort CSV or Excel (optional — demo is already loaded)",
            type=["csv", "xlsx", "xls"],
            key="uplift_upload",
            help=f"Required: {UPLIFT_EXPECTED}",
        )
        st.caption("Needs binary 'treatment' (0/1), binary 'retained' (0/1), and numeric account features.")

        col_a, col_b = st.columns(2)
        unit_cost = col_a.number_input(
            "Intervention Cost (USD per user)",
            min_value=0.1,
            max_value=100.0,
            value=1.50,
            step=0.25,
            help="Average dollar cost to send a discount, credit, SMS nudge, or success outreach to one user.",
        )
        col_a.caption("Raise this if your offer is expensive — the optimizer narrows targeting to the most persuadable users.")

        retain_val = col_b.number_input(
            "Retention Value (USD per saved user)",
            min_value=1.0,
            max_value=1000.0,
            value=25.00,
            step=1.0,
            help="Expected gross margin or revenue earned when one at-risk customer stays instead of cancelling.",
        )
        col_b.caption("Raise this for higher-LTV tiers — allows you to profitably target a wider slice of accounts.")

        if st.button(
            "Run & Save Uplift ROI Simulation",
            type="primary",
            key="run_uplift",
            help="Re-estimates causal uplift, optimal target %, and net profit, and saves scored cohorts to Tab 5.",
        ):
            if uploaded_u is not None:
                cohort_df, read_err = _read_tabular_upload(uploaded_u, UPLIFT_EXPECTED, UPLIFT_EXAMPLE)
                if read_err is not None:
                    st.error(read_err)
                    cohort_df = None
                else:
                    val_err = _validate_uplift_df(cohort_df)
                    if val_err is not None:
                        st.error(val_err)
                        cohort_df = None
            else:
                cohort_df = _load_demo_csv("enterprise_uplift_cohort.csv")
                if cohort_df is None:
                    st.error("Demo uplift cohort CSV not found in `data/`. Run `data/generate_enterprise_demo.py`.")

            if cohort_df is not None:
                try:
                    with st.spinner("Running survival analysis, T-Learner uplift, and ROI sweep..."):
                        _run_and_store_uplift(cohort_df, unit_cost=unit_cost, retain_val=retain_val, persist=True, ws_id=ws_id)
                        st.session_state["uplift_source"] = "custom" if uploaded_u is not None else "demo"
                    st.success("Simulation completed and scored cohorts saved to Persisted Audit History (Tab 5).")
                except Exception as exc:
                    st.error(
                        f"Could not complete uplift simulation ({exc}).\n\n"
                        f"Expected columns: {UPLIFT_EXPECTED}\nExample row: {UPLIFT_EXAMPLE}"
                    )

        if "uplift_summary" in st.session_state:
            u = st.session_state["uplift_summary"]
            _render_kpi_strip([
                (
                    "Qini Coefficient",
                    f"{u['qini_coefficient']:.2f}",
                    "targeting skill",
                    "good" if u["qini_coefficient"] > 0 else "bad",
                    "Measures how much smarter uplift targeting is than random selection. Positive = beats random.",
                ),
                (
                    "Optimal Target Share",
                    f"{u['optimal_targeting_pct']}%",
                    "top-ranked cohort",
                    "info",
                    "Exact percentage of accounts to message so you earn peak net profit without wasting discounts.",
                ),
                (
                    "Optimal Net Profit",
                    f"${u['optimal_net_profit_usd']:,.2f}",
                    f"{u['optimal_roi_pct']:.0f}% ROI",
                    "good" if u["optimal_net_profit_usd"] > 0 else "bad",
                    "Estimated holdout revenue saved minus campaign cost at the optimal targeting cutoff.",
                ),
                (
                    "Gain vs. Treat-All",
                    f"${u['profit_gain_vs_treat_all_usd']:+,.2f}",
                    "budget saved",
                    "good" if u["profit_gain_vs_treat_all_usd"] >= 0 else "warn",
                    "Extra dollars kept compared with blasting the offer to 100% of customers.",
                ),
            ])

            sweep = st.session_state["uplift_sweep"]
            u_left, u_right = st.columns(2)
            with u_left:
                fig_roi = go.Figure()
                fig_roi.add_scatter(
                    x=sweep["pct_targeted"],
                    y=sweep["net_profit_usd"],
                    mode="lines+markers",
                    line=dict(color=ACCENT, width=2.4),
                    marker=dict(size=6, color=ACCENT),
                    name="Net Profit (USD)",
                )
                fig_roi.add_hline(
                    y=u["treat_all_net_profit_usd"],
                    line_dash="dash",
                    line_color=COLOR_CRIMSON,
                    annotation_text="Treat-All Baseline",
                    annotation_font=dict(family="Fira Code, monospace", size=10, color=COLOR_CRIMSON),
                )
                _style_plotly_fig(fig_roi, title="Net Policy Profit Curve (Where Profit Peaks)", height=350, show_legend=True)
                fig_roi.update_layout(xaxis_title="% of Customers Targeted", yaxis_title="Net Profit (USD)")
                st.plotly_chart(fig_roi, width="stretch", config=PLOTLY_CONFIG)
                _render_chart_callout(
                    "What This Profit Curve Shows & What To Do",
                    "Shows net dollar profit as you expand outreach from the highest-uplift users (left) to everyone (right). The dashed red line shows profit if you message all 100%.",
                    "Stop your campaign right at the highest peak of the blue curve — messaging anyone further right costs more than it saves.",
                )

            with u_right:
                qini_df = st.session_state.get("uplift_qini")
                if qini_df is not None and not qini_df.empty:
                    fig_qini = go.Figure()
                    fig_qini.add_scatter(
                        x=qini_df["fraction_targeted"] * 100.0,
                        y=qini_df["qini_incremental_saves"],
                        mode="lines",
                        line=dict(color=COLOR_EMERALD, width=2.4),
                        name="Uplift Model",
                    )
                    fig_qini.add_scatter(
                        x=qini_df["fraction_targeted"] * 100.0,
                        y=qini_df["random_baseline"],
                        mode="lines",
                        line=dict(color=TEXT_MUTED, width=1.6, dash="dash"),
                        name="Random Targeting",
                    )
                    _style_plotly_fig(fig_qini, title="Qini Curve (Extra Saves vs. Random Targeting)", height=350, show_legend=True)
                    fig_qini.update_layout(xaxis_title="% of Customers Targeted", yaxis_title="Incremental Saves")
                    st.plotly_chart(fig_qini, width="stretch", config=PLOTLY_CONFIG)
                    _render_chart_callout(
                        "What This Qini Curve Shows & What To Do",
                        "Compares extra customers saved by our model (green) versus picking users out of a hat (dashed gray).",
                        "Whenever green sits clearly above gray, prioritize outreach using our uplift rank rather than blasting everyone or guessing manually.",
                    )

            surv_map = st.session_state.get("uplift_survival")
            if surv_map:
                fig_surv = go.Figure()
                palette = [COLOR_CRIMSON, COLOR_AMBER, COLOR_EMERALD, ACCENT]
                for idx, (cohort_name, curve) in enumerate(sorted(surv_map.items())):
                    fig_surv.add_scatter(
                        x=curve["days"],
                        y=np.asarray(curve["survival"]) * 100.0,
                        mode="lines",
                        line=dict(color=palette[idx % len(palette)], width=2.2, shape="hv"),
                        name=cohort_name,
                    )
                _style_plotly_fig(fig_surv, title="Kaplan-Meier Survival Curves by Friction Cohort", height=340, show_legend=True)
                fig_surv.update_layout(xaxis_title="Tenure (Days)", yaxis_title="Still Active (%)", yaxis=dict(range=[0, 102]))
                st.plotly_chart(fig_surv, width="stretch", config=PLOTLY_CONFIG)
                _render_chart_callout(
                    "What This Survival Curve Shows & What To Do",
                    "Tracks how long customers stay active depending on their onboarding friction group. Lower curves lose accounts faster.",
                    "Direct customer success check-ins and simplified onboarding flows to the lowest curve — that is where preventable churn concentrates.",
                )

            st.markdown("#### Customer Targeting Quadrants (Who to Message vs. Skip)")
            st.dataframe(st.session_state["uplift_cohorts"], width="stretch", hide_index=True)

    # ── TAB 4: BOARDROOM PDF MEMO ─────────────────────────────────────────────
    with tab_memo:
        st.subheader("Compile Boardroom Diagnostic PDF Memo")
        st.caption(
            "Combines the active findings from Tabs 1, 2, and 3 into a single board-ready PDF executive summary "
            "you can email directly to leadership or NGO directors."
        )
        client_label = st.text_input(
            "Client / Report Title",
            value=ws_name,
            help="Organization or project name printed on the cover page and running header of the PDF memo.",
        )
        st.caption("Customize this heading before exporting for a specific client or board meeting.")

        if st.button(
            "Generate Boardroom PDF",
            type="primary",
            key="gen_pdf",
            help="Builds a fresh PDF combining your current psychometric, friction theme, and ROI uplift summaries.",
        ):
            try:
                out_dir = Path(get_settings().artifacts_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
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
                    width="stretch",
                )
                st.success(f"Compiled {pdf_file.name} ({pdf_file.stat().st_size:,} bytes).")
            except Exception as exc:
                st.error(f"Could not generate the Boardroom PDF memo: {exc}")

    # ── TAB 5: PERSISTED AUDIT HISTORY ────────────────────────────────────────
    with tab_runs:
        st.subheader("Persisted Audit Runs (SQLite Log)")
        st.caption(
            "Every time you click 'Run & Save' in Tab 1 or Tab 3, a timestamped snapshot is recorded here "
            "so teams can compare past and current audits."
        )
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
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.info(
                "No saved snapshots yet. On first visit, demo previews run cleanly in memory so this log stays uncluttered. "
                "Click **Run & Save Psychometric Audit** (Tab 1) or **Run & Save Uplift ROI Simulation** (Tab 3) to record your first run."
            )

    st.markdown("---")
    _render_glossary()


if __name__ == "__main__":
    main()
