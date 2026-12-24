# BehaviorOS Engine

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/behavior-os-engine/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/behavior-os-engine](https://github.com/TanveerD1/behavior-os-engine)

A full-stack, multi-tenant **Behavioral Intelligence SaaS monorepo** unifying psychometric survey auditing, 2PL Item Response Theory (IRT), qualitative NLP friction extraction, Kaplan-Meier survival modeling, LightGBM T-Learner uplift optimization, and automated boardroom PDF reporting—backed by FastAPI, SQLAlchemy (SQLite / PostgreSQL-ready), Streamlit, Docker, and GitHub Actions CI.

## Business Problem

Product, growth, and research teams routinely stitch together fragile notebooks to diagnose why surveys produce noisy scores, why customers complain in open-ended text, and which cohorts actually respond to retention nudges. BehaviorOS Engine packages these methods into one reproducible, API-key-authenticated platform with quota metering, persisted audit runs, and one-click executive memos.

## Architecture Diagram

```mermaid
flowchart LR
    UI["Streamlit SaaS Console\n(frontend/app.py)"] --> ENG["Analytical Engines\n(Psychometrics · IRT · NLP · Uplift)"]
    API["FastAPI REST API\n(X-API-Key Auth + OpenAPI)"] --> ENG
    API --> DB[("SQLAlchemy ORM\nSQLite / PostgreSQL")]
    UI --> DB
    ENG --> PDF["FPDF2 Boardroom\nDiagnostic Memo"]
    ENG --> VIZ["Plotly HTML + 1200x700 PNG\n& GitHub Pages (/docs)"]
```

## Core REST API Endpoints

All `/v1/*` routes (except workspace provisioning) require `X-API-Key: <key>`. Provision a key via `POST /v1/workspaces` or supply an optional `DEFAULT_API_KEY` in your local `.env` (auto-generates a random key when unset).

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

## Visual Results

Static high-resolution charts (`1200×700` px) render natively below; interactive Plotly counterparts live at [tanveerd1.github.io/behavior-os-engine](https://tanveerd1.github.io/behavior-os-engine/).

![BehaviorOS Psychometric Sanitization & 2PL IRT Diagnostics](outputs/psychometric_irt_overview.png)

![BehaviorOS NLP Qualitative Friction Intelligence](outputs/nlp_friction_themes.png)

![BehaviorOS Causal Retention Survival & Uplift Budget Optimizer](outputs/causal_uplift_roi.png)

A sample compiled boardroom PDF memo is included at [`outputs/BehaviorOS_Boardroom_Diagnostic_Memo.pdf`](outputs/BehaviorOS_Boardroom_Diagnostic_Memo.pdf).

## Data Provenance, Assumptions & Limitations

- **Data Provenance:** Bundled demo CSVs (`data/enterprise_survey.csv`, `data/enterprise_feedback_text.csv`, `data/enterprise_uplift_cohort.csv`) and showcase metrics are **deterministic synthetic datasets (`seed=42`)** generated to mirror real enterprise structures—not proprietary client records.
- **Psychometrics & 2PL IRT Assumptions:** Likert items are treated as approximately interval for Pearson EFA; speeder/straight-liner cutoffs require questionnaire-specific calibration; 2PL IRT assumes unidimensionality, local independence, and zero pseudo-guessing ($c_i = 0$).
- **NLP Theme Extraction Assumptions:** CPU-only TF-IDF + NMF captures lexical frequency cleanly without GPU overhead, but misses sarcasm, negation, and multilingual code-switching without dense embeddings or human-coded validation.
- **Causal Uplift & Survival Assumptions:** T-Learner uplift assumes unconfoundedness (randomized or well-adjusted treatment assignment), positivity/overlap, SUTVA (no cross-account interference), and non-informative right censoring in Kaplan-Meier survival curves.
- **Production Readiness:** Before deploying with live customer data, replace `DEFAULT_API_KEY`, point `DATABASE_URL` to managed PostgreSQL, terminate TLS behind a reverse proxy, and calibrate unit economics (`intervention_cost_usd`, `retention_value_usd`) against recent holdout experiments.

## Quickstart Commands

### Local (CPU-Only Python 3.12)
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
