"""FPDF2 boardroom PDF diagnostic memo compiler with Latin-1 safety."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fpdf import FPDF


def _latin1(text: Any) -> str:
    """Sanitize arbitrary text to Latin-1 so core FPDF fonts never raise encoding errors."""
    s = str(text)
    replacements = {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u2026": "...",
        "\u03b1": "alpha",
        "\u03b8": "theta",
        "\u03ba": "kappa",
        "\u03c7": "chi",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u00d7": "x",
        "\u2192": "->",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", "replace").decode("latin-1")


class _MemoPDF(FPDF):
    """Styled executive boardroom PDF memo layout."""

    def __init__(self, title: str, client_name: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.memo_title = _latin1(title)
        self.client_name = _latin1(client_name)
        self.set_auto_page_break(auto=True, margin=16)

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "B", 8.5)
        self.set_text_color(71, 85, 105)
        self.cell(0, 6, f"BehaviorOS Engine  |  {self.client_name}", align="L")
        self.ln(7)
        self.set_draw_color(203, 213, 225)
        self.line(12, self.get_y(), 198, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_draw_color(226, 232, 240)
        self.line(12, self.get_y(), 198, self.get_y())
        self.ln(2)
        self.set_font("Helvetica", "", 7.5)
        self.set_text_color(100, 116, 139)
        self.cell(
            145,
            5,
            "BehaviorOS Engine | Quantitative Behavioral Science & Psychometrics (SFU B.A. Psych / USIU-Africa B.Sc. DS)",
            align="L",
        )
        self.cell(0, 5, f"Page {self.page_no()}", align="R")


def _section_heading(pdf: FPDF, text: str) -> None:
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, _latin1(text), new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(56, 189, 248)
    pdf.set_line_width(0.6)
    pdf.line(12, pdf.get_y(), 65, pdf.get_y())
    pdf.set_line_width(0.2)
    pdf.ln(3)


def _kpi_row(pdf: FPDF, cards: list[tuple[str, str, str]]) -> None:
    w = (186 - (len(cards) - 1) * 4) / len(cards)
    y0 = pdf.get_y()
    for i, (label, val, sub) in enumerate(cards):
        x = 12 + i * (w + 4)
        pdf.set_fill_color(241, 245, 249)
        pdf.set_draw_color(203, 213, 225)
        pdf.rect(x, y0, w, 20, style="DF")
        pdf.set_xy(x + 2.5, y0 + 2.5)
        pdf.set_font("Helvetica", "B", 6.8)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(w - 5, 4, _latin1(label.upper()))
        pdf.set_xy(x + 2.5, y0 + 7)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(w - 5, 6, _latin1(val))
        pdf.set_xy(x + 2.5, y0 + 13.5)
        pdf.set_font("Helvetica", "", 7)
        pdf.set_text_color(2, 132, 199)
        pdf.cell(w - 5, 4, _latin1(sub))
    pdf.set_y(y0 + 24)


def compile_boardroom_memo_pdf(
    output_path: str | Path,
    client_name: str = "Acme Enterprise Demo",
    psychometric_summary: dict[str, Any] | None = None,
    nlp_summary: dict[str, Any] | None = None,
    uplift_summary: dict[str, Any] | None = None,
    chart_paths: list[str | Path] | None = None,
) -> Path:
    """Compile a boardroom-ready executive PDF diagnostic memo via FPDF2.

    Args:
        output_path: Destination PDF file path.
        client_name: Workspace or client organization label.
        psychometric_summary: Output summary dictionary from psychometric_engine.
        nlp_summary: Output summary dictionary from nlp_friction_engine.
        uplift_summary: Output summary dictionary from causal_uplift_engine.
        chart_paths: Optional PNG chart paths to embed as full-width visual plates.

    Returns:
        Resolved Path pointing to the written PDF file.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    pdf = _MemoPDF("Boardroom Behavioral Diagnostic Memo", client_name)
    pdf.set_margins(12, 12, 12)
    pdf.add_page()

    # Cover banner
    pdf.set_fill_color(11, 17, 32)
    pdf.rect(0, 0, 210, 44, style="F")
    pdf.set_xy(12, 10)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(56, 189, 248)
    pdf.cell(0, 5, "BEHAVIOROS ENGINE  |  EXECUTIVE DIAGNOSTIC MEMORANDUM", new_x="LMARGIN", new_y="NEXT")
    pdf.set_xy(12, 17)
    pdf.set_font("Helvetica", "B", 19)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 9, _latin1(client_name), new_x="LMARGIN", new_y="NEXT")
    pdf.set_xy(12, 29)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(
        0,
        5,
        _latin1(f"Prepared: {today}  |  Modules: Psychometrics & 2PL IRT, NLP Friction, Causal Uplift & ROI"),
    )
    pdf.set_y(50)

    # Top-line KPI cards
    cards: list[tuple[str, str, str]] = []
    if psychometric_summary:
        cards.append((
            "Retained Sample",
            f"{psychometric_summary.get('retained_respondents', 0):,}",
            f"-{psychometric_summary.get('removal_rate_pct', 0):.1f}% anomalies removed",
        ))
        cards.append((
            "Mean Alpha (Clean)",
            f"{psychometric_summary.get('mean_clean_alpha', 0):.3f}",
            f"KMO {psychometric_summary.get('efa', {}).get('kmo', 0):.3f}",
        ))
    if nlp_summary:
        cards.append((
            "Top Friction Theme",
            str(nlp_summary.get("top_theme", "N/A"))[:16],
            f"{nlp_summary.get('total_texts', 0):,} comments coded",
        ))
    if uplift_summary:
        cards.append((
            "Optimal Net Profit",
            f"${uplift_summary.get('optimal_net_profit_usd', 0):,.0f}",
            f"Target top {uplift_summary.get('optimal_targeting_pct', 0)}%",
        ))
    if cards:
        _kpi_row(pdf, cards[:4])

    # Executive Summary paragraph
    _section_heading(pdf, "1. Executive Summary")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(30, 41, 59)
    summary_lines = [
        "This diagnostic synthesizes measurement reliability, unstructured customer friction, and causal retention uplift into a single boardroom decision memo.",
    ]
    if psychometric_summary:
        summary_lines.append(
            f"Survey hygiene removed {psychometric_summary['removed_respondents']:,} low-quality records "
            f"({psychometric_summary['removal_rate_pct']:.1f}%), lifting mean Cronbach's alpha from "
            f"{psychometric_summary['mean_raw_alpha']:.3f} to {psychometric_summary['mean_clean_alpha']:.3f}."
        )
    if uplift_summary:
        summary_lines.append(
            f"Causal T-Learner targeting yields ${uplift_summary['optimal_net_profit_usd']:,.2f} net profit "
            f"on the holdout cohort versus ${uplift_summary['treat_all_net_profit_usd']:,.2f} under Treat-All "
            f"(+${uplift_summary['profit_gain_vs_treat_all_usd']:,.2f} net gain)."
        )
    pdf.multi_cell(0, 5.2, _latin1(" ".join(summary_lines)))

    # Psychometrics Table
    if psychometric_summary and psychometric_summary.get("construct_reliability"):
        _section_heading(pdf, "2. Psychometric Reliability & EFA Diagnostics")
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_fill_color(226, 232, 240)
        pdf.set_text_color(15, 23, 42)
        col_w = [62, 22, 26, 28, 24, 24]
        headers = ["Construct", "Items", "Raw Alpha", "Clean Alpha", "Lift", "Status"]
        for w, h in zip(col_w, headers):
            pdf.cell(w, 6.5, h, border=1, fill=True, align="C")
        pdf.ln()
        pdf.set_font("Helvetica", "", 8.5)
        for row in psychometric_summary["construct_reliability"]:
            vals = [
                str(row["construct"]),
                str(row["n_items"]),
                f"{row['raw_alpha']:.3f}",
                f"{row['clean_alpha']:.3f}",
                f"+{row['alpha_lift']:.3f}" if row["alpha_lift"] >= 0 else f"{row['alpha_lift']:.3f}",
                "PASS" if row["passes_0_70"] else "REVIEW",
            ]
            for w, v in zip(col_w, vals):
                pdf.cell(w, 6, _latin1(v), border=1, align="C" if w < 60 else "L")
            pdf.ln()

    # NLP Theme Table
    if nlp_summary and nlp_summary.get("themes"):
        _section_heading(pdf, "3. Qualitative Friction Themes (TF-IDF + NMF)")
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_fill_color(226, 232, 240)
        col_w = [52, 20, 22, 24, 68]
        for w, h in zip(col_w, ["Theme", "Count", "Share %", "Sentiment", "Top Keywords"]):
            pdf.cell(w, 6.5, h, border=1, fill=True, align="C")
        pdf.ln()
        pdf.set_font("Helvetica", "", 8)
        for row in nlp_summary["themes"][:6]:
            vals = [
                str(row["theme"]),
                str(row["count"]),
                f"{row['share_pct']:.1f}%",
                f"{row['mean_sentiment']:+.2f}",
                str(row["top_keywords"])[:42],
            ]
            for w, v in zip(col_w, vals):
                pdf.cell(w, 6, _latin1(v), border=1, align="L" if w >= 50 else "C")
            pdf.ln()

    # Causal Uplift Cohort Table
    if uplift_summary and uplift_summary.get("cohorts"):
        _section_heading(pdf, "4. Causal Uplift Segments & Policy ROI")
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_fill_color(226, 232, 240)
        col_w = [36, 20, 20, 24, 24, 62]
        for w, h in zip(col_w, ["Segment", "Users", "Share %", "Mean Uplift", "Est. Saves", "Recommended Action"]):
            pdf.cell(w, 6.5, h, border=1, fill=True, align="C")
        pdf.ln()
        pdf.set_font("Helvetica", "", 8)
        for row in uplift_summary["cohorts"]:
            vals = [
                str(row["segment_name"]),
                str(row["user_count"]),
                f"{row['share_pct']:.1f}%",
                f"{row['mean_uplift']:+.3f}",
                f"{row['expected_incremental_saves']:+.1f}",
                str(row["recommended_action"])[:38],
            ]
            for w, v in zip(col_w, vals):
                pdf.cell(w, 6, _latin1(v), border=1, align="L" if w in (36, 62) else "C")
            pdf.ln()

    # Embed visual plates
    valid_charts = [Path(p) for p in (chart_paths or []) if Path(p).exists()]
    if valid_charts:
        pdf.add_page()
        _section_heading(pdf, "5. Diagnostic Visual Plates")
        for idx, img_path in enumerate(valid_charts):
            if idx > 0 and idx % 2 == 0:
                pdf.add_page()
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(51, 65, 85)
            pdf.cell(0, 6, _latin1(img_path.stem.replace("_", " ").title()), new_x="LMARGIN", new_y="NEXT")
            pdf.image(str(img_path), x=12, w=186)
            pdf.ln(5)

    # Caveat note
    pdf.ln(3)
    _section_heading(pdf, "Methodological Notes & Limitations")
    pdf.set_font("Helvetica", "", 8.2)
    pdf.set_text_color(71, 85, 105)
    pdf.multi_cell(
        0,
        4.6,
        _latin1(
            "All benchmark outputs generated on the bundled demo dataset are synthetic (seed=42) and intended for "
            "architectural verification. Production deployment requires calibrating speeder thresholds, reverse-coded "
            "wording, intervention unit costs, and causal ignorability checks against live randomized experiment data."
        ),
    )

    pdf.output(str(dest))
    return dest.resolve()
