# BehaviorOS Engine

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/behavior-os-engine/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/behavior-os-engine](https://github.com/TanveerD1/behavior-os-engine)

**Full-Stack, Multi-Tenant Behavioral Intelligence Platform — Survey Quality Auditing, 2PL Item Response Theory, NLP Feedback Themes, Retention Survival, Causal Uplift ROI Optimization, and Boardroom PDF Memos**

### Quick-Jump Table of Contents
- [2. TL;DR Executive Summary (30-Second Read)](#2-tldr-executive-summary-30-second-read)
- [3. The Real-World Business Problem (In Plain English)](#3-the-real-world-business-problem-in-plain-english)
- [4. The Psychology Behind Human Behavior Here](#4-the-psychology-behind-human-behavior-here)
- [5. Data Science Translated (Zero-Jargon Dictionary)](#5-data-science-translated-zero-jargon-dictionary)
- [6. Step-by-Step Pipeline Walkthrough (Input → Output)](#6-step-by-step-pipeline-walkthrough-input--output)
- [7. Visual Results & "How to Read Every Chart" Guide](#7-visual-results--how-to-read-every-chart-guide)
- [8. Benchmark Results & Concrete ROI Impact](#8-benchmark-results--concrete-roi-impact)
- [9. Data Provenance, Honest Limitations & 3-Command Quickstart](#9-data-provenance-honest-limitations--3-command-quickstart)

---

## 2. TL;DR Executive Summary (30-Second Read)

- **What it is:** An all-in-one, self-hosted software platform (REST API + web dashboard + database + PDF report generator) that cleans customer surveys, reads open-ended complaints, tracks when users quit, and calculates exactly who should receive a retention offer.
- **Who it is for:** CEOs, VP Product leaders, Growth/CRM heads, UX research leads, and NGO Monitoring & Evaluation (M&E) directors who want repeatable, boardroom-ready answers without stitching together fragile spreadsheets or notebooks.
- **What goes in:** Three simple CSV files—survey ratings (`enterprise_survey.csv`), open-ended customer comments (`enterprise_feedback_text.csv`), and customer usage/experiment logs (`enterprise_uplift_cohort.csv`)—uploaded via the web console or REST API.
- **What comes out:** Verified reliability scores, coded complaint themes with sentiment, retention survival curves, customer-level targeting lists (`Persuadables`, `Sure Things`, `Lost Causes`, `Sleeping Dogs`), interactive HTML charts, static PNGs, JSON metrics, and a compiled PDF boardroom memo.
- **Bottom-line business impact:** Removes **17.0%** contaminated survey responses (lifting mean Cronbach's α from **0.717 → 0.859**), condenses **1,200** free-text comments into **5** prioritized pain-point themes, and increases retention campaign net profit from **\$646.83** (Treat-All) to **\$1,154.03** (**+\$507.20 / +78.4% more profit** on a 1,200-user holdout cohort by targeting only the top **70%**).

---

## 3. The Real-World Business Problem (In Plain English)

Imagine a SaaS company or nonprofit running quarterly surveys and spending thousands of dollars every month trying to keep customers from leaving. Right now, most teams fall into three costly traps:

1. **Garbage-In Survey Scores:** Roughly 1 in 6 respondents either rush through the survey in seconds or click the exact same rating on every row. Product leaders see mediocre scores, debate the wrong roadmap changes, and never realize the data itself is noisy.
2. **Unread Text Complaints:** Open-ended comments sit in spreadsheets nobody has time to read completely. Leadership reacts to the loudest single anecdote instead of knowing whether **40.7%** of complaints are about slow support replies or **24.4%** are about pricing surprises.
3. **Blunt "Blast Everyone" Retention Offers:** Marketing sends the same \$1.50 discount or email nudge to *every* account. That pays loyal customers who were never leaving, wastes money on accounts already gone, and—worst of all—annoys customers who cancel *because* the email reminded them to unsubscribe.

**BehaviorOS Engine solves all three leaks inside one auditable, API-key-protected system**—turning raw data into a single executive memo anyone in the boardroom can act on immediately.

---

## 4. The Psychology Behind Human Behavior Here

Three well-documented behavioral principles explain why the data looks the way it does:

- **Satisficing in Surveys (Why Bad Rows Happen):** When people feel rushed or bored, they stop reading carefully and take mental shortcuts—clicking straight down the same column (*straight-lining*) or racing through questions faster than a human can read (*speeding*). Removing those shortcuts reveals the true attitudes of thoughtful respondents.
- **Emotional Salience & Negativity Bias in Open Text:** Customers rarely write comments when everything works smoothly; they speak up most sharply when they hit confusion, waiting delays, or unexpected fees. Grouping text by theme and tone prevents one angry anecdote from overshadowing systemic pain points.
- **Reactance & Cognitive Friction in Retention:** Early confusion (*cognitive friction*—too many tab switches, long time-to-first-value, repeated tickets) steadily erodes habit formation, causing early abandonment. Meanwhile, unsolicited emails can trigger *psychological reactance* among certain customers (*Sleeping Dogs*), who feel nudged or reminded to cancel—turning a "helpful" campaign into self-inflicted churn.

---

## 5. Data Science Translated (Zero-Jargon Dictionary)

> **Everyday Analogy:** Think of BehaviorOS Engine like a **hospital triage & diagnostic suite** for your customer data. First it checks if the thermometer is broken (survey cleaning & IRT), then it listens to the patient's symptoms in plain English (NLP themes), tracks recovery odds over time (survival curves), and finally prescribes treatment *only* to patients who will actually get better from the medicine (causal uplift modeling).

| Technical Term | Plain-English Meaning | Why It Matters Financially |
| --- | --- | --- |
| **Speeder / Straight-Liner Filter** | Automatic rule that flags respondents who finished too fast or picked identical answers on every question. | Stops bots and bored clickers from distorting million-dollar roadmap or grant decisions. |
| **Cronbach's Alpha (α)** | A `0` to `1` score showing whether survey questions aimed at the same topic agree with each other (`≥ 0.70` is acceptable, `≥ 0.80` is strong). | Proves your KPI tracker measures real customer sentiment instead of random noise. |
| **KMO & Bartlett's Test** | Sanity checks asking: *"Are there clear, shared themes hidden inside these survey answers?"* (`KMO ≥ 0.80` is great; `p < 0.05` is good). | Confirms your survey actually measures distinct concepts (Trust, Usability, Value, Adoption). |
| **2PL Item Response Theory (IRT)** | A precision grading model that scores *each question* on how **hard** it is to agree with (*difficulty `b`*) and how sharply it separates happy from unhappy users (*discrimination `a`*). | Lets you trim weak questions and keep shorter surveys that get higher completion rates. |
| **TF-IDF + NMF Topic Modeling** | A lightweight text organizer that groups thousands of comments into recurring themes based on distinctive words (runs on any standard laptop CPU). | Replaces days of manual reading with instant complaint counts and priority shares. |
| **Lexicon Sentiment Score** | A `-1.0` (very negative) to `+1.0` (very positive) mood score calculated from positive and negative words in each comment. | Separates high-volume neutral chatter from urgent, anger-driven churn risks. |
| **Kaplan-Meier Survival Curve** | A timeline showing what percentage of customers are still active on Day 30, Day 90, Day 180—grouped by early friction level. | Pinpoints *when* customers quit so onboarding fixes land before the drop-off cliff. |
| **T-Learner Causal Uplift** | Two side-by-side prediction models (one for nudged users, one for control users) subtracted together to estimate *how much the nudge itself* changed each user's odds of staying. | Stops wasting retention budget on people who stay anyway, leave anyway, or react badly. |
| **Qini Coefficient & AUUC** | Scorecards measuring how well the targeting list puts genuinely persuadable customers at the very top of the queue. | Higher numbers mean more dollars saved per dollar spent on outreach. |
| **Persuadables / Sure Things / Lost Causes / Sleeping Dogs** | Four action buckets: *Persuadables* stay because of the nudge; *Sure Things* stay anyway; *Lost Causes* leave anyway; *Sleeping Dogs* are hurt by the nudge. | Lets managers fund *Persuadables* and strictly suppress *Sleeping Dogs*. |

---

## 6. Step-by-Step Pipeline Walkthrough (Input → Output)

```mermaid
flowchart LR
    IN["3 Input CSVs\n(Survey · Feedback · Uplift Cohort)"] --> API["FastAPI REST API (X-API-Key)\n& Streamlit Console (frontend/app.py)"]
    API --> PSY["Step 1: Psychometrics\nFilter + Alpha + EFA + 2PL IRT"]
    API --> NLP["Step 2: NLP Engine\nTF-IDF + NMF + Sentiment"]
    API --> UPL["Step 3: Causal Engine\nKaplan-Meier + T-Learner + ROI Sweep"]
    PSY --> DB[("SQLAlchemy ORM\nSQLite / PostgreSQL")]
    NLP --> DB
    UPL --> DB
    DB --> OUT["Outputs:\nPDF Memo · 3 PNGs · 3 Plotly HTMLs · JSON"]
```

### Exact Input Columns

1. **`data/enterprise_survey.csv`** *(1,500 rows × 19 columns)*:
   `respondent_id`, `completion_seconds`, `true_anomaly` *(benchmark label only)*, plus 16 five-point Likert items across 4 constructs (`TR_1`–`TR_4_R` Trust, `US_1`–`US_4_R` Usability, `VL_1`–`VL_4_R` Value, `AD_1`–`AD_4_R` Adoption; `_R` denotes reverse-worded items).
2. **`data/enterprise_feedback_text.csv`** *(1,200 rows × 3 columns)*:
   `feedback_id`, `feedback_text`, `true_theme` *(benchmark label only)*.
3. **`data/enterprise_uplift_cohort.csv`** *(4,000 rows × 12 columns)*:
   `account_id`, `engagement_score`, `onboarding_steps_completed`, `tab_switches_first_session`, `time_to_first_value_mins`, `support_tickets`, `weekly_active_days`, `friction_cohort`, `treatment`, `retained`, `tenure_days`, `true_cate` *(benchmark label only)*.

### Numbered Processing Steps

1. **Authenticate & Meter Quota:** Every tenant workspace receives a unique `X-API-Key` stored in SQLAlchemy (`SQLite` locally or `PostgreSQL` in production). Requests are logged and counted against monthly workspace quotas.
2. **Sanitize & Validate Survey Data:** Removes speeders and straight-liners, reverse-scores `_R` items, checks Cronbach's α before vs. after cleaning, verifies 4-factor structure via KMO/Bartlett/EFA, and fits a **2PL IRT** model (MML-EM) to score every question's difficulty and discrimination.
3. **Code Free-Text Customer Feedback:** Converts comments to weighted word phrases (TF-IDF), extracts 5 recurring themes (NMF), and computes mean sentiment polarity per theme on a standard CPU.
4. **Estimate Retention Survival & Causal Uplift:** Splits the cohort to evaluate holdout users (`N = 1,200`), plots 180-day Kaplan-Meier survival curves across Low/Moderate/High Friction cohorts, trains a LightGBM T-Learner uplift model, and sweeps targeting percentages (`5%` to `100%`) using unit economics (`$1.50` nudge cost, `$25.00` retention value) to locate maximum net profit.
5. **Persist & Export Boardroom Deliverables:** Saves structured runs and `ScoredCohorts` to the database and generates outputs in `outputs/`:
   - `BehaviorOS_Boardroom_Diagnostic_Memo.pdf` — Ready-to-share executive PDF memo.
   - `psychometric_irt_overview.png` / `.html` — Survey reliability & 2PL IRT map.
   - `nlp_friction_themes.png` / `.html` — Complaint volume & sentiment chart.
   - `causal_uplift_roi.png` / `.html` — Survival curves & net profit ROI sweep.
   - `showcase_metrics.json` — Exact machine-readable benchmark metrics.

### Core REST API Endpoints

All `/v1/*` routes (except workspace provisioning) require `X-API-Key: <key>`. Provision a key via `POST /v1/workspaces` or set an optional `DEFAULT_API_KEY` in your local `.env` (auto-generates a random key when unset).

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service liveness & database backend check |
| `POST` | `/v1/workspaces` | Provision new tenant workspace and emit API key once |
| `GET` | `/v1/workspaces/me` | Inspect authenticated workspace metadata |
| `GET` | `/v1/workspaces/{id}/usage` | Retrieve monthly quota utilization & run breakdown |
| `POST` | `/v1/audits/survey` | Run anomaly filter, Cronbach's α, EFA, 2PL IRT, & NLP themes |
| `GET` | `/v1/audits/{run_id}` | Fetch persisted survey audit record |
| `POST` | `/v1/simulations/uplift` | Run Kaplan-Meier survival, T-Learner uplift, & ROI sweep |
| `GET` | `/v1/simulations/{run_id}` | Fetch persisted uplift simulation & `ScoredCohorts` |

---

## 7. Visual Results & "How to Read Every Chart" Guide

Interactive Plotly versions live at [tanveerd1.github.io/behavior-os-engine](https://tanveerd1.github.io/behavior-os-engine/). A sample compiled executive PDF report is included at [`outputs/BehaviorOS_Boardroom_Diagnostic_Memo.pdf`](outputs/BehaviorOS_Boardroom_Diagnostic_Memo.pdf).

### Chart 1: Psychometric Sanitization & 2PL IRT Diagnostics
![BehaviorOS Psychometric Sanitization & 2PL IRT Diagnostics](outputs/psychometric_irt_overview.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - *Left panel:* **X-axis** = the 4 survey topics (`Trust`, `Usability`, `Value`, `Adoption`). **Y-axis** = **Cronbach's Alpha** (`0.0` to `1.0`), measuring how consistently questions in each topic hang together.
  - *Right panel:* **X-axis** = **Item Difficulty (`b`)** (further right means harder for customers to agree with). **Y-axis** = **Item Discrimination (`a`)** (higher means better at separating satisfied from dissatisfied customers). Dot color shows **Peak Fisher Information** (brighter yellow = more informative question).
- **What to Look For:**
  - *Left panel:* Compare gray bars (**Raw Alpha**) against bright blue bars (**Sanitized Alpha**) relative to the **dashed red line at `0.70`**. All 4 raw bars barely hover above `0.70` (`0.704`–`0.732`), while every cleaned blue bar jumps cleanly to **`0.855`–`0.866`** (mean lift **+0.142**).
  - *Right panel:* Top-left bright yellow dots (`AD_1`, `AD_3`, `AD_2`) are the strongest, most informative survey items (`a > 1.40`, `Peak Fisher Info > 0.50`). Bottom-right dark purple dots (`VL_4_R`, `VL_3`) are harder to agree with and less diagnostic (`a < 1.10`). Notice the `_R` reverse-worded items sit noticeably farther right (`b ≈ 1.08–1.22`), confirming negative wording is cognitively harder to answer.
- **Business Decision Rule:** Never report executive KPIs until sanitized α exceeds `0.80` on every topic. If you must shorten a survey to reduce drop-off, **drop bottom-left/bottom-right dark purple items first** and protect top-row yellow/green items.

### Chart 2: NLP Qualitative Friction Intelligence
![BehaviorOS NLP Qualitative Friction Intelligence](outputs/nlp_friction_themes.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - *Left panel:* **X-axis** = **Share of Feedback (%)** across all `1,200` comments. **Y-axis** = the 5 automatically discovered customer themes.
  - *Right panel:* **X-axis** = **Mean Lexicon Sentiment (`-1.0` very negative to `+1.0` very positive)**, aligned row-for-row with the themes on the left.
- **What to Look For:**
  - Purple volume bars show **`Support Delay`** is the single largest topic at **40.7% (488 comments)**, followed by **`Onboarding Confusion`** at **20.8% (249)**. Notice **`Hidden Fee Anxiety (2)`** (**15.3%, 184**) and **`Hidden Fee Anxiety`** (**9.1%, 109**) represent two phrasing clusters of the same pricing-surprise problem—**24.4% (293 comments) combined**.
  - On the right, **red bars extending left of `0.00`** mean negative mood (`Onboarding Confusion` and `Hidden Fee Anxiety` both hit **`-1.00`**; `Hidden Fee Anxiety (2)` is **`-0.703`**; `Support Delay` is **`-0.460`**). Only **`Core Product Value`** (**14.2%, 170 comments**) shows a **green bar pointing right at `+1.00`**.
- **Business Decision Rule:** Prioritize fixes in the **top-volume + most-negative** quadrant first: cut ticket reply times (`Support Delay`), clarify onboarding steps (`Onboarding Confusion`, `-1.00` tone), and remove renewal/pricing surprises (`24.4%` combined negative mentions). Quote `Core Product Value` language verbatim in marketing copy.

### Chart 3: Causal Retention Survival & Uplift Budget Optimizer
![BehaviorOS Causal Retention Survival & Uplift Budget Optimizer](outputs/causal_uplift_roi.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - *Left panel:* **X-axis** = **Tenure (Days)** from Day 0 to Day 180. **Y-axis** = **Survival Probability (%)**—the share of accounts still active on that day.
  - *Right panel:* **X-axis** = **Holdout Cohort Targeted (%)** (`5%` to `100%`, ranked from most-persuadable to least-persuadable). **Y-axis** = **Net Policy Profit (USD)** after subtracting the `$1.50` nudge cost from `$25.00` saved account value.
- **What to Look For:**
  - *Left panel:* Three sharply separated curves (log-rank `p = 2.13 × 10⁻¹¹²`). **Green (`Low Friction`)** retains **`86.3%`** at Day 90 and **`79.1%`** at Day 180. **Orange (`Moderate Friction`)** drops to **`64.8%`** (Day 90) and **`58.7%`** (Day 180). **Red (`High Friction`)** plunges early, leaving just **`27.0%`** at Day 90 and **`23.6%`** at Day 180.
  - *Right panel:* The blue line climbs above the **red dashed Treat-All baseline (`$646.83`)**, peaks at the **green circle: Top 70% targeted = `$1,154.03` net profit (`91.59%` ROI)**, then falls sharply past 70% as the campaign begins hitting *Sleeping Dogs* (`397` holdout users, mean uplift **`-0.1272`**) whose retention *drops* when nudged.
- **Business Decision Rule:** Fix first-session friction during the **first 30 days** (where the red curve falls steepest). For retention campaigns, **stop targeting at the peak of the ROI curve (`Top 70%`)** and strictly suppress the bottom ~30% *Sleeping Dogs* cohort—capturing **+\$507.20 more net profit** than messaging everyone.

---

## 8. Benchmark Results & Concrete ROI Impact

All figures below come directly from [`outputs/showcase_metrics.json`](outputs/showcase_metrics.json) (deterministic synthetic benchmark, `seed=42`).

| Capability | Key Metric | Verified Result | Concrete Operational / ROI Impact |
| --- | --- | --- | --- |
| **Survey Sanitization** | Respondents Quarantined | **255 / 1,500 (17.0%)** (`150` straight-liners, `105` speeders) | Prevents 1 in 6 careless responses from skewing product/grant priorities |
| **Construct Reliability** | Mean Cronbach's α | **0.7167 → 0.8590 (+0.1423 lift)** | All 4 constructs jump from borderline (`0.70`–`0.73`) to research-grade (`0.85`–`0.87`) |
| **Factor Structure (EFA)** | KMO / Bartlett's χ² | **KMO = 0.8901**, χ² = **9,481.23** (`p = 0.0`), **0** cross-loading items | Confirms clean separation of Trust, Usability, Value, and Adoption |
| **2PL IRT Calibration** | Convergence & Fit | **17 iterations**, mean discrimination `a = 1.240`, difficulty `b = [0.543, 1.224]` | Ranks every question's diagnostic power to trim survey length safely |
| **NLP Friction Coding** | Comments Coded | **1,200 comments → 5 themes** (`38.13%` SVD variance explained) | Surfaces **Support Delay (40.7%)** and **Hidden Fee Anxiety (24.4% combined)** automatically |
| **Survival Modeling** | Day-180 Retention Gap | **79.14% (Low)** vs. **23.63% (High)** (**55.5 pp gap**, `p = 2.13 × 10⁻¹¹²`) | Identifies early-friction users months before renewal loss |
| **Uplift Profit Sweep** | Holdout Net Profit (`N = 1,200`) | **\$1,154.03 (Top 70%)** vs. **\$646.83 (Treat-All)** | **+\$507.20 (+78.4%) net profit gain**, **91.59% ROI**, `Qini = 9.661`, `AUUC = 0.0282` |

### Holdout Uplift Cohort Breakdown (`N = 1,200`, unit cost `\$1.50`, value `\$25.00`, break-even lift `6.0%`)

| Cohort | Users | Share | Mean Uplift | Expected Saves | Recommended Action |
| --- | ---: | ---: | ---: | ---: | --- |
| **Persuadables** | 582 | 48.50% | `+0.2405` | `+139.98` | Target with retention nudge (positive net ROI) |
| **Sure Things** | 95 | 7.92% | `+0.0161` | `+1.53` | Suppress nudge; preserve margin |
| **Lost Causes** | 126 | 10.50% | `+0.0223` | `+2.81` | Suppress nudge; route to low-cost win-back later |
| **Sleeping Dogs** | 397 | 33.08% | `-0.1272` | `-50.50` | **Exclude strictly**; nudges reduce retention |

---

## 9. Data Provenance, Honest Limitations & 3-Command Quickstart

- **Data Provenance:** All bundled demo CSVs (`enterprise_survey.csv`, `enterprise_feedback_text.csv`, `enterprise_uplift_cohort.csv`) and benchmark figures are **deterministic synthetic datasets (`seed=42`)** engineered to mirror realistic enterprise workloads—**not** proprietary client records.
- **Honest Statistical Assumptions & Limitations:**
  - *Psychometrics & 2PL IRT:* Pearson EFA treats 5-point ordinal Likert responses as approximately interval; speeder/straight-liner thresholds must be calibrated to your real questionnaire length; 2PL IRT assumes unidimensionality per construct, local independence, and zero pseudo-guessing (`cᵢ = 0`).
  - *NLP Theme Extraction:* CPU-only TF-IDF + NMF captures word frequency cleanly without GPU overhead, but can miss sarcasm, negation, and multilingual code-switching—and can split similar phrasing into sibling clusters (seen here with `Hidden Fee Anxiety` and `Hidden Fee Anxiety (2)`).
  - *Causal Uplift & Survival:* T-Learner uplift assumes unconfoundedness (ideally randomized A/B holdout data), positivity/overlap, and no cross-account spillover (SUTVA). The sawtooth bumps on the Net Policy ROI curve reflect finite-sample noise on `N = 1,200` holdout users. Kaplan-Meier assumes non-informative right censoring.
- **Before Production Deployment:** Configure a managed PostgreSQL `DATABASE_URL`, provision tenant API keys dynamically (never commit secrets), place TLS termination behind a reverse proxy, calibrate `intervention_cost_usd` and `retention_value_usd` against real finance margins, and retrain uplift models on randomized holdout experiments.

### Local Quickstart (CPU-Only Python 3.12)
```powershell
pip install -r requirements.txt
python data/generate_enterprise_demo.py
pytest -v
uvicorn backend.main:app --reload --port 8000
streamlit run frontend/app.py
```

### Docker Compose (API + Frontend)
```bash
docker compose up --build
```
- FastAPI OpenAPI docs: `http://localhost:8000/docs`
- Streamlit SaaS Console: `http://localhost:8501`
