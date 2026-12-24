# BehaviorOS Engine

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/behavior-os-engine/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/behavior-os-engine](https://github.com/TanveerD1/behavior-os-engine)

Multi-tenant behavioral intelligence platform covering survey quality auditing, 2PL Item Response Theory, NLP feedback themes, retention survival, causal uplift ROI optimization, and boardroom PDF memos.

### Quick jump
- [TL;DR executive summary](#2-tldr-executive-summary-30-second-read)
- [The business problem](#3-the-real-world-business-problem-in-plain-english)
- [The psychology behind human behavior here](#4-the-psychology-behind-human-behavior-here)
- [Data science dictionary](#5-data-science-translated-zero-jargon-dictionary)
- [Pipeline walkthrough](#6-step-by-step-pipeline-walkthrough-input-to-output)
- [Visual results](#7-visual-results-and-how-to-read-every-chart)
- [Benchmark results and ROI](#8-benchmark-results-and-concrete-roi-impact)
- [Data provenance, limitations, and quickstart](#9-data-provenance-honest-limitations-and-3-command-quickstart)

## 2. TL;DR executive summary (30-second read)

- What it is: a self-hosted software platform (REST API, web dashboard, database, and PDF report generator) that cleans customer surveys, reads open-ended complaints, tracks when users quit, and estimates who should get a retention offer.
- Who it is for: CEOs, VP Product leaders, Growth/CRM heads, UX research leads, and NGO Monitoring & Evaluation (M&E) directors who want repeatable answers without fragile spreadsheets.
- What goes in: three CSV files uploaded via the web console or REST API: survey ratings (`enterprise_survey.csv`), open-ended customer comments (`enterprise_feedback_text.csv`), and customer usage/experiment logs (`enterprise_uplift_cohort.csv`).
- What comes out: reliability scores, coded complaint themes with sentiment, retention survival curves, customer-level targeting lists (`Persuadables`, `Sure Things`, `Lost Causes`, `Sleeping Dogs`), interactive HTML charts, static PNGs, JSON metrics, and a compiled PDF memo.
- Bottom-line impact: removes 17.0% contaminated survey responses (lifting mean Cronbach's α from 0.717 to 0.859), groups 1,200 free-text comments into 5 prioritized pain-point themes, and increases retention campaign net profit from \$646.83 (Treat-All) to \$1,154.03 (+\$507.20 / +78.4% on a 1,200-user holdout cohort by targeting the top 70%).

## 3. The real-world business problem (in plain English)

SaaS companies and nonprofits running quarterly surveys and spending money on retention often hit three costly leaks:

1. Noisy survey scores: roughly 1 in 6 respondents rushes through the survey in seconds or clicks the same rating on every row. Product leaders see mediocre scores and argue over the wrong roadmap changes without realizing the data is polluted.
2. Unread text complaints: open-ended comments sit in spreadsheets nobody reads completely. Leadership reacts to the loudest anecdote instead of knowing whether 40.7% of complaints are about slow support replies or 24.4% are about pricing surprises.
3. Blunt retention blasts: marketing sends the same \$1.50 discount or email nudge to every account. That pays loyal customers who were staying anyway, wastes spend on accounts already gone, and annoys customers who cancel because the email reminded them to unsubscribe.

BehaviorOS Engine fixes all three leaks inside one auditable, API-key-protected system, turning raw data into a single executive memo.

## 4. The psychology behind human behavior here

Three behavioral patterns explain why the data looks the way it does:

- Satisficing in surveys: when people feel rushed or bored, they take mental shortcuts, clicking straight down the same column (*straight-lining*) or racing through questions faster than a human can read (*speeding*). Removing those shortcuts reveals how thoughtful respondents actually feel.
- Emotional salience and negativity bias in open text: customers rarely write comments when everything works smoothly; they speak up when they hit confusion, waiting delays, or unexpected fees. Grouping text by theme and tone stops one angry anecdote from overshadowing systemic problems.
- Reactance and cognitive friction in retention: early confusion (too many tab switches, slow time-to-first-value, repeated tickets) erodes habit formation and drives early abandonment. Unsolicited emails can also trigger psychological reactance among *Sleeping Dogs*, reminding them to cancel and creating self-inflicted churn.

## 5. Data science translated (zero-jargon dictionary)

> Everyday analogy: BehaviorOS Engine works like a triage suite for customer data. First it checks if the thermometer is broken (survey cleaning and IRT), then it listens to symptoms in plain English (NLP themes), tracks recovery odds over time (survival curves), and prescribes treatment only to patients who improve from it (causal uplift modeling).

| Technical term | Plain-English meaning | Why it matters financially |
| --- | --- | --- |
| Speeder / straight-liner filter | Rule that flags respondents who finished too fast or picked identical answers on every question. | Stops bots and bored clickers from distorting roadmap or grant decisions. |
| Cronbach's Alpha (α) | A `0` to `1` score showing whether survey questions aimed at the same topic agree with each other (`≥ 0.70` acceptable, `≥ 0.80` strong). | Confirms your KPI tracker measures real sentiment instead of noise. |
| KMO and Bartlett's test | Checks asking whether clear shared themes sit inside the survey answers (`KMO ≥ 0.80` is great; `p < 0.05` is good). | Confirms your survey measures distinct concepts (Trust, Usability, Value, Adoption). |
| 2PL Item Response Theory (IRT) | Scores each question on how hard it is to agree with (difficulty `b`) and how sharply it separates happy from unhappy users (discrimination `a`). | Lets you trim weak questions to keep shorter surveys with higher completion rates. |
| TF-IDF + NMF topic modeling | Lightweight text organizer that groups comments into recurring themes using distinctive words (runs on a laptop CPU). | Replaces days of manual reading with instant complaint counts and shares. |
| Lexicon sentiment score | A `-1.0` (very negative) to `+1.0` (very positive) mood score built from positive and negative words in each comment. | Separates neutral chatter from urgent, anger-driven churn risks. |
| Kaplan-Meier survival curve | Timeline showing what percentage of customers remain active on Day 30, Day 90, and Day 180 by early friction level. | Pinpoints when customers quit so onboarding fixes land before the drop-off cliff. |
| T-Learner causal uplift | Two prediction models (one for nudged users, one for control users) subtracted to estimate how much the nudge changed each user's odds of staying. | Stops wasting retention budget on people who stay anyway, leave anyway, or react badly. |
| Qini coefficient and AUUC | Scorecards measuring how well the targeting list ranks genuinely persuadable customers at the top. | Higher numbers mean more dollars saved per dollar spent on outreach. |
| Persuadables / Sure Things / Lost Causes / Sleeping Dogs | Four buckets: Persuadables stay because of the nudge; Sure Things stay anyway; Lost Causes leave anyway; Sleeping Dogs are hurt by the nudge. | Lets managers fund Persuadables and suppress Sleeping Dogs. |

## 6. Step-by-step pipeline walkthrough (input to output)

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

### Exact input columns

1. `data/enterprise_survey.csv` (1,500 rows × 19 columns):
   `respondent_id`, `completion_seconds`, `true_anomaly` (benchmark label only), plus 16 five-point Likert items across 4 constructs (`TR_1`-`TR_4_R` Trust, `US_1`-`US_4_R` Usability, `VL_1`-`VL_4_R` Value, `AD_1`-`AD_4_R` Adoption; `_R` denotes reverse-worded items).
2. `data/enterprise_feedback_text.csv` (1,200 rows × 3 columns):
   `feedback_id`, `feedback_text`, `true_theme` (benchmark label only).
3. `data/enterprise_uplift_cohort.csv` (4,000 rows × 12 columns):
   `account_id`, `engagement_score`, `onboarding_steps_completed`, `tab_switches_first_session`, `time_to_first_value_mins`, `support_tickets`, `weekly_active_days`, `friction_cohort`, `treatment`, `retained`, `tenure_days`, `true_cate` (benchmark label only).

### Numbered processing steps

1. Authenticate and meter quota: each tenant workspace gets a unique `X-API-Key` stored in SQLAlchemy (SQLite locally or PostgreSQL in production). Requests are logged against monthly workspace quotas.
2. Sanitize and validate survey data: removes speeders and straight-liners, reverse-scores `_R` items, checks Cronbach's α before vs. after cleaning, checks 4-factor structure via KMO/Bartlett/EFA, and fits a 2PL IRT model (MML-EM) to score difficulty and discrimination.
3. Code free-text customer feedback: converts comments to weighted word phrases (TF-IDF), extracts 5 recurring themes (NMF), and computes mean sentiment polarity per theme on CPU.
4. Estimate retention survival and causal uplift: splits the cohort to evaluate holdout users (`N = 1,200`), plots 180-day Kaplan-Meier survival curves across Low/Moderate/High Friction cohorts, trains a LightGBM T-Learner uplift model, and sweeps targeting percentages (`5%` to `100%`) using unit economics (`$1.50` nudge cost, `$25.00` retention value) to locate maximum net profit.
5. Persist and export deliverables: saves structured runs and `ScoredCohorts` to the database and writes outputs to `outputs/`:
   - `BehaviorOS_Boardroom_Diagnostic_Memo.pdf`: compiled executive PDF memo.
   - `psychometric_irt_overview.png` / `.html`: survey reliability and 2PL IRT map.
   - `nlp_friction_themes.png` / `.html`: complaint volume and sentiment chart.
   - `causal_uplift_roi.png` / `.html`: survival curves and net profit ROI sweep.
   - `showcase_metrics.json`: machine-readable benchmark metrics.

### Core REST API endpoints

All `/v1/*` routes (except workspace provisioning) require `X-API-Key: <key>`. Provision a key via `POST /v1/workspaces` or set an optional `DEFAULT_API_KEY` in your local `.env` (auto-generates a random key when unset).

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service liveness and database backend check |
| `POST` | `/v1/workspaces` | Provision new tenant workspace and emit API key once |
| `GET` | `/v1/workspaces/me` | Inspect authenticated workspace metadata |
| `GET` | `/v1/workspaces/{id}/usage` | Retrieve monthly quota utilization and run breakdown |
| `POST` | `/v1/audits/survey` | Run anomaly filter, Cronbach's α, EFA, 2PL IRT, and NLP themes |
| `GET` | `/v1/audits/{run_id}` | Fetch persisted survey audit record |
| `POST` | `/v1/simulations/uplift` | Run Kaplan-Meier survival, T-Learner uplift, and ROI sweep |
| `GET` | `/v1/simulations/{run_id}` | Fetch persisted uplift simulation and `ScoredCohorts` |

## 7. Visual results and how to read every chart

Interactive Plotly versions live at [tanveerd1.github.io/behavior-os-engine](https://tanveerd1.github.io/behavior-os-engine/). A compiled executive PDF report is in [`outputs/BehaviorOS_Boardroom_Diagnostic_Memo.pdf`](outputs/BehaviorOS_Boardroom_Diagnostic_Memo.pdf).

### Chart 1: Psychometric sanitization and 2PL IRT diagnostics
![BehaviorOS Psychometric Sanitization and 2PL IRT Diagnostics](outputs/psychometric_irt_overview.png)

- Axes:
  - Left panel: X-axis is the 4 survey topics (`Trust`, `Usability`, `Value`, `Adoption`). Y-axis is Cronbach's Alpha (`0.0` to `1.0`), measuring internal consistency.
  - Right panel: X-axis is Item Difficulty (`b`, further right means harder to agree with). Y-axis is Item Discrimination (`a`, higher means better separation between satisfied and dissatisfied users). Dot color shows Peak Fisher Information (brighter yellow = more informative).
- Reading the chart:
  - Left panel: compare gray bars (Raw Alpha) against blue bars (Sanitized Alpha) relative to the dashed red line at `0.70`. All 4 raw bars sit barely above `0.70` (`0.704` to `0.732`), while every cleaned blue bar reaches `0.855` to `0.866` (mean lift `+0.142`).
  - Right panel: top-left bright yellow dots (`AD_1`, `AD_3`, `AD_2`) are the most informative items (`a > 1.40`, `Peak Fisher Info > 0.50`). Bottom-right dark purple dots (`VL_4_R`, `VL_3`) are harder to agree with and less diagnostic (`a < 1.10`). Reverse-worded `_R` items sit noticeably farther right (`b ≈ 1.08-1.22`), confirming negative wording takes more effort to answer.
- Decision rule: wait to report executive KPIs until sanitized α exceeds `0.80` on every topic. To shorten a survey, drop dark purple bottom-row items first and keep top-row yellow/green items.

### Chart 2: NLP qualitative friction intelligence
![BehaviorOS NLP Qualitative Friction Intelligence](outputs/nlp_friction_themes.png)

- Axes:
  - Left panel: X-axis is Share of Feedback (%) across all `1,200` comments. Y-axis is the 5 discovered customer themes.
  - Right panel: X-axis is Mean Lexicon Sentiment (`-1.0` very negative to `+1.0` very positive), aligned row-for-row with the themes on the left.
- Reading the chart:
  - Purple volume bars show `Support Delay` is the largest topic at 40.7% (488 comments), followed by `Onboarding Confusion` at 20.8% (249). `Hidden Fee Anxiety (2)` (15.3%, 184) and `Hidden Fee Anxiety` (9.1%, 109) are two phrasing clusters of the same pricing-surprise issue, totaling 24.4% (293 comments).
  - On the right, red bars pointing left of `0.00` mean negative mood (`Onboarding Confusion` and `Hidden Fee Anxiety` both hit `-1.00`; `Hidden Fee Anxiety (2)` is `-0.703`; `Support Delay` is `-0.460`). Only `Core Product Value` (14.2%, 170 comments) points right at `+1.00`.
- Decision rule: fix top-volume, most-negative themes first: cut ticket reply times (`Support Delay`), clarify onboarding steps (`Onboarding Confusion`, `-1.00` tone), and remove renewal/pricing surprises (24.4% combined). Quote `Core Product Value` language verbatim in marketing copy.

### Chart 3: Causal retention survival and uplift budget optimizer
![BehaviorOS Causal Retention Survival and Uplift Budget Optimizer](outputs/causal_uplift_roi.png)

- Axes:
  - Left panel: X-axis is Tenure (Days) from Day 0 to Day 180. Y-axis is Survival Probability (%), the share of accounts still active on that day.
  - Right panel: X-axis is Holdout Cohort Targeted (%, `5%` to `100%`, ranked from most persuadable to least). Y-axis is Net Policy Profit (USD) after subtracting the `$1.50` nudge cost from `$25.00` saved account value.
- Reading the chart:
  - Left panel: three separated curves (log-rank `p = 2.13 × 10⁻¹¹²`). Green (`Low Friction`) retains `86.3%` at Day 90 and `79.1%` at Day 180. Orange (`Moderate Friction`) drops to `64.8%` (Day 90) and `58.7%` (Day 180). Red (`High Friction`) plunges early, leaving `27.0%` at Day 90 and `23.6%` at Day 180.
  - Right panel: the blue line climbs above the red dashed Treat-All baseline (`$646.83`), peaks at the green circle (Top 70% targeted = `$1,154.03` net profit, `91.59%` ROI), then drops past 70% as it starts reaching *Sleeping Dogs* (`397` holdout users, mean uplift `-0.1272`) whose retention falls when nudged.
- Decision rule: fix first-session friction inside the first 30 days, where the red curve falls steepest. For retention campaigns, stop targeting at the peak of the ROI curve (Top 70%) and suppress the bottom ~30% *Sleeping Dogs* cohort to capture +\$507.20 more net profit than messaging everyone.

## 8. Benchmark results and concrete ROI impact

All figures below come from [`outputs/showcase_metrics.json`](outputs/showcase_metrics.json) (deterministic synthetic benchmark, `seed=42`).

| Capability | Key metric | Verified result | Operational / ROI impact |
| --- | --- | --- | --- |
| Survey sanitization | Respondents quarantined | 255 / 1,500 (17.0%) (`150` straight-liners, `105` speeders) | Prevents 1 in 6 careless responses from skewing product/grant priorities |
| Construct reliability | Mean Cronbach's α | 0.7167 to 0.8590 (+0.1423 lift) | All 4 constructs move from borderline (`0.70-0.73`) to research-grade (`0.85-0.87`) |
| Factor structure (EFA) | KMO / Bartlett's χ² | KMO = 0.8901, χ² = 9,481.23 (`p = 0.0`), 0 cross-loading items | Confirms clean separation of Trust, Usability, Value, and Adoption |
| 2PL IRT calibration | Convergence and fit | 17 iterations, mean discrimination `a = 1.240`, difficulty `b = [0.543, 1.224]` | Ranks each question's diagnostic power to trim survey length safely |
| NLP friction coding | Comments coded | 1,200 comments to 5 themes (`38.13%` SVD variance explained) | Surfaces Support Delay (40.7%) and Hidden Fee Anxiety (24.4% combined) automatically |
| Survival modeling | Day-180 retention gap | 79.14% (Low) vs. 23.63% (High) (55.5 pp gap, `p = 2.13 × 10⁻¹¹²`) | Spots early-friction users months before renewal loss |
| Uplift profit sweep | Holdout net profit (`N = 1,200`) | \$1,154.03 (Top 70%) vs. \$646.83 (Treat-All) | +\$507.20 (+78.4%) net profit gain, 91.59% ROI, `Qini = 9.661`, `AUUC = 0.0282` |

### Holdout uplift cohort breakdown (`N = 1,200`, unit cost \$1.50, value \$25.00, break-even lift `6.0%`)

| Cohort | Users | Share | Mean uplift | Expected saves | Recommended action |
| --- | ---: | ---: | ---: | ---: | --- |
| Persuadables | 582 | 48.50% | `+0.2405` | `+139.98` | Target with retention nudge (positive net ROI) |
| Sure Things | 95 | 7.92% | `+0.0161` | `+1.53` | Suppress nudge; preserve margin |
| Lost Causes | 126 | 10.50% | `+0.0223` | `+2.81` | Suppress nudge; route to low-cost win-back later |
| Sleeping Dogs | 397 | 33.08% | `-0.1272` | `-50.50` | Exclude strictly; nudges reduce retention |

## 9. Data provenance, honest limitations, and 3-command quickstart

- Data provenance: all bundled demo CSVs (`enterprise_survey.csv`, `enterprise_feedback_text.csv`, `enterprise_uplift_cohort.csv`) and benchmark figures are deterministic synthetic datasets (`seed=42`) shaped to match enterprise workloads, not client records.
- Statistical assumptions and limitations:
  - Psychometrics and 2PL IRT: Pearson EFA treats 5-point ordinal Likert responses as approximately interval; speeder/straight-liner thresholds must be calibrated to your real questionnaire length; 2PL IRT assumes unidimensionality per construct, local independence, and zero pseudo-guessing (`cᵢ = 0`).
  - NLP theme extraction: CPU-only TF-IDF + NMF captures word frequency without GPU overhead, but can miss sarcasm, negation, and multilingual code-switching, and can split similar phrasing into sibling clusters (as seen with `Hidden Fee Anxiety` and `Hidden Fee Anxiety (2)`).
  - Causal uplift and survival: T-Learner uplift assumes unconfoundedness (ideally randomized A/B holdout data), positivity/overlap, and no cross-account spillover (SUTVA). Sawtooth bumps on the Net Policy ROI curve reflect finite-sample noise on `N = 1,200` holdout users. Kaplan-Meier assumes non-informative right censoring.
- Before production deployment: configure a managed PostgreSQL `DATABASE_URL`, provision tenant API keys dynamically (never commit secrets), place TLS termination behind a reverse proxy, calibrate `intervention_cost_usd` and `retention_value_usd` against real finance margins, and retrain uplift models on randomized holdout experiments.

### Local quickstart (CPU-only Python 3.12)
```powershell
pip install -r requirements.txt
python data/generate_enterprise_demo.py
pytest -v
uvicorn backend.main:app --reload --port 8000
streamlit run frontend/app.py
```

### Docker Compose (API + frontend)
```bash
docker compose up --build
```
- FastAPI OpenAPI docs: `http://localhost:8000/docs`
- Streamlit SaaS Console: `http://localhost:8501`
