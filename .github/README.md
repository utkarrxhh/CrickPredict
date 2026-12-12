# CrickPredict

CrickPredict forecasts player fantasy points for IPL match pools and builds an XI under configurable contest constraints. It combines time-aware feature engineering, scenario-specific XGBoost models, predictive intervals, and mixed-integer optimization in a Streamlit dashboard covering **10 franchises and 45 match pairings**.

**[Open the Live Demo](https://crickpredict-ai.streamlit.app/)** · [v3.0.2 release](https://github.com/utkarrxhh/CrickPredict/releases/tag/v3.0.2) · [Technical walkthrough](../README_V3.md)

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-235C48)
![SciPy and HiGHS](https://img.shields.io/badge/MILP-SciPy%20%2F%20HiGHS-365B8C)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B)
![Parquet](https://img.shields.io/badge/Data-PyArrow%20%2F%20Parquet-536279)

![CrickPredict dashboard overview with the Mumbai–Bengaluru example](../docs/screenshots_v3/01-overview.png)

## Architecture and ML pipeline

```mermaid
flowchart LR
    H[Cricsheet match history and player IDs] --> F[Strictly earlier-date features]
    P[Manual match pool or CSV import] --> F
    F --> X[Frozen XGBoost regressors]
    X --> R[Conditional points and predictive intervals]
    R --> D[Streamlit dashboard]
    R --> A[Participation-adjusted expected points]
    U[User-supplied activation probabilities] --> A
    A --> M[SciPy and HiGHS lineup optimizer]
    M --> D
    O[Chronological holdout outcomes] --> E[Frozen evaluation]
    X --> E
```

- **Features.** The pipeline uses 160 engineered numerical features, including historical player form, venue and opponent context, batting-entry position, and over-band workloads. It excludes same-day and future observations from prediction features.
- **Forecasts.** Two frozen XGBoost regressors estimate expected points conditional on playing under reconstructed bowler and non-bowler scoring scenarios. Models were fitted through 2022 and selected using 2023 development outcomes.
- **Uncertainty.** Late-2023 residual quantiles produce conditional P10, P50, and P90 estimates. Interval width is constant within each scoring scenario. When activation probability is known, the dashboard multiplies the conditional mean by that probability for participation-adjusted ranking.
- **Optimization.** A mixed-integer linear program jointly chooses players, captain, and vice-captain to maximize projected points under credit, role, franchise, lock, and exclusion constraints. It can also generate alternatives with overlap and exposure limits.

## Scientific evaluation

The frozen walk-forward holdout covered **148 matches and 3,542 eligible player-match observations** in 2025–2026. The evaluator generated all predictions for a calendar date before reading that date’s outcomes.

| Bowler scoring scenario | MAE (points) ↓ | RMSE (points) ↓ | Spearman ↑ | Mean top-five precision ↑ |
| --- | ---: | ---: | ---: | ---: |
| Direct XGBoost V2 | 33.70 | 42.93 | 0.221 | 32.84% |
| Historical mean | 34.43 | 43.77 | 0.180 | 28.51% |
| Recent form | 36.12 | 46.47 | 0.158 | 28.51% |
| V1 HGB partial score | 33.40 | 43.22 | 0.186 | 31.35% |
| Random ranking expectation | — | — | 0.000 | 20.90% |

The top-five precision gain over random ranking was **11.94 percentage points**, about **57.1% relative**. Precision measures how many of each match’s predicted top five finished in the realized top five. The V1 partial-score baseline had lower MAE, while direct XGBoost had lower RMSE and higher Spearman correlation. The nominal 80% conditional P10–P90 interval covered **80.63%** of bowler-scenario outcomes and **80.49%** of non-bowler-scenario outcomes. [Full evaluation, bootstrap intervals, and frozen protocol](../docs/final_evaluation_v1.md)

### Limitations

The evaluation uses retrospectively eligible candidate pools and reconstructed scoring without verified historical contest credits. The results describe ranking, forecast error, and interval coverage for that cohort. They do not establish overall prediction accuracy, prospective contest performance, or joint lineup risk. Future fixtures, squads, and confirmed playing XIs must be entered manually or supplied through supported imports. Historical squad suggestions are based on prior appearances. CrickPredict has no automated live IPL feed.

## Dashboard and usage

![Optimized fantasy XI displayed on the cricket ground visualization](../docs/screenshots_v3/05-optimized-fantasy-xi.png)

Choose **Load MI–RCB example**, then **Load suggested squads** and **Generate optimized Fantasy XI**. The historical replay produced 22 player predictions and displayed 693.72 projected points for the optimal XI under the sample settings. Roles, credits, and activation probabilities in the example are illustrative.

[Match Centre](../docs/screenshots_v3/02-match-centre.png) · [Player Predictions](../docs/screenshots_v3/03-player-predictions.png) · [Conditional intervals](../docs/screenshots_v3/04-conditional-uncertainty.png) · [Alternative Lineups](../docs/screenshots_v3/06-alternative-lineups.png) · [Model Analytics](../docs/screenshots_v3/07-final-model-analytics.png)

## Run locally

Use Python 3.13. On macOS, the XGBoost wheel requires a compatible OpenMP runtime. From the repository root on macOS or Linux, install the pinned runtime dependencies and provision the existing v3.0.1 archive used by v3.0.2.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r deploy/requirements.txt
curl -fL -o crickpredict-v3-runtime.zip \
  https://github.com/utkarrxhh/CrickPredict/releases/download/v3.0.1/crickpredict-v3-runtime.zip
.venv/bin/python -m deploy.runtime_v3 install crickpredict-v3-runtime.zip
.venv/bin/python -m streamlit run deploy/streamlit_app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501`. The [workspace guide](../docs/ipl_squad_workspace_v3.md) describes manual match inputs, fixture and candidate CSVs, and source-attributed squad imports.

## Deployment, tests, and security

Streamlit Community Cloud runs `deploy/streamlit_app.py` on Python 3.13. The entry point verifies the compact runtime archive and its payload against the [pinned manifest](../release/runtime-v3.json) before serving predictions. The downloader restricts HTTPS redirect hosts and enforces a deadline. Hosted squad references and lineup settings are scoped to the current session. [Deployment architecture and smoke-test setup](../docs/release_deployment_v3.md)

The independent macOS research suite previously passed **216 tests**. The v3.0.2 local regression suite passed **115 tests**, including coverage of all 45 franchise pairings, and browser checks exercised seven pages in Light and Dark at desktop, tablet, and mobile widths. Run the compact hosted smoke test after installing the dependencies above.

```bash
PYTHONPATH=src:. .venv/bin/python -m deploy.smoke_v3 --archive crickpredict-v3-runtime.zip
```

## Repository structure

| Path | Contents |
| --- | --- |
| [`app/`](../app/) | Streamlit dashboard, match workflows, and visualizations |
| [`src/crickpredict/`](../src/crickpredict/) | Feature computation, inference, and fantasy optimization |
| [`scripts/`](../scripts/) | Research, evaluation, and regression entry points |
| [`tests/`](../tests/) | Workflow, model, optimizer, and runtime tests |
| [`deploy/`](../deploy/) and [`release/`](../release/) | Hosted entry point, pinned environment, and runtime manifest |
| [`artifacts/`](../artifacts/) and [`docs/`](../docs/) | Frozen reports, methodology, screenshots, and deployment guides |

## Author, attribution, and licensing

Built by **Utkarsh Rai**. [GitHub profile](https://github.com/utkarrxhh)

Project-owned source code is licensed under the [MIT License](../LICENSE). IPL match data and player identities come from Cricsheet and the Cricsheet People Register under the Open Data Commons Attribution License 1.0. Credit goes to Cricsheet and its contributors. The bundled fitted model snapshots have separate exact-archive redistribution authorization. CrickPredict is an independent project unaffiliated with the IPL, Dream11, or Cricsheet. [Cricsheet licensing](https://cricsheet.org/licensing/) · [Runtime distribution and attribution](../docs/runtime_distribution_notice_v3.md)
