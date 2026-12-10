# CrickPredict

CrickPredict is a local IPL fantasy analytics workbench. It reconstructs player histories, predicts scenario-specific fantasy points and solves a constrained lineup with joint captain and vice-captain selection. The dashboard includes a historical pilot with illustrative contest inputs.

## What it does

- **Date-safe features.** The model uses 112 original numerical features and 48 advanced features for batting entry, bowling workload, exponentially weighted form and historical usage.
- **Scenario-specific predictions.** Two direct XGBoost models estimate conditional fantasy points under bowler and non-bowler scoring scenarios. Manual activation probabilities produce a separate adjusted mean.
- **Mathematical lineup construction.** SciPy MILP selects players, captain and vice-captain jointly. It verifies credits, roles, franchise limits, locks and exclusions, and can generate sequential alternatives.
- **Final scientific evaluation.** A frozen walk-forward protocol evaluates all 148 reserved matches. The interactive dashboard keeps its original development-only history.

## Architecture

```mermaid
flowchart LR
    A[Cricsheet IPL data and Register] --> B[Normalized Parquet and split manifests]
    B --> C[Date-scoped original and advanced feature engines]
    D[Manual pool or CSV] --> C
    C --> E[Frozen fantasy models and residual calibration]
    E --> F[Conditional projections and manual activation]
    F --> G[MILP lineup and captaincy]
    E --> H[Streamlit predictions and analytics]
    G --> H
    B --> I[Separate walk-forward evaluator]
    I --> J[Aggregate final holdout report]
    J --> H
```

The normalized data contains 1,243 matches, 295,732 deliveries, 28,106 player-match records and 816 player identities. Raw cricket data and stable identities come from Cricsheet and the Cricsheet Register. Read the local [Register attribution](data/reference/cricsheet_register/ATTRIBUTION.md), [normalized data dictionary](docs/normalized_data_dictionary.md) and [fantasy target dictionary](docs/fantasy_points_data_dictionary.md) before repackaging data. [Cricsheet match data](https://cricsheet.org/matches/) · [Cricsheet Register](https://cricsheet.org/register/)

## Local installation and launch

Use Python 3.13 and the existing `.venv` in the prepared workspace. A fresh Mac environment can be recreated with the pinned requirements after obtaining the expected processed data and trusted model artifacts. Other platforms require a platform-compatible lock file. See [deployment readiness](docs/deployment_readiness_v2.md) for the bundle and dependency checks.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Launch from the project root and open `http://127.0.0.1:8501`.

```bash
PYTHONPATH=src:. .venv/bin/python -m streamlit run app/crickpredict_dashboard_v2.py \
  --server.headless true --server.address 127.0.0.1 --server.port 8501 \
  --browser.gatherUsageStats false --theme.base dark --theme.backgroundColor '#090F19' \
  --theme.secondaryBackgroundColor '#131E2C' --theme.textColor '#EDF5FF' \
  --theme.primaryColor '#C8F469'
```

Choose **Load corrected pilot** on Overview, then open **Player Predictions** and **Fantasy Team Builder**. Select **Optimize XI** to generate the 11-player lineup. The pilot uses the 10 May 2024 Gujarat Titans–Chennai Super Kings match. Gill and Sai Sudharsan use illustrative BAT roles, while Wade uses WK. The 22-player subset, credits, statuses, probabilities and locks are also illustrative. The default 91-credit example projected **702.60 points**, with Shubman Gill as captain and Ruturaj Gaikwad as vice-captain. Two distinct alternatives projected **692.68** and **690.12** points.

For a new match, enter the two franchises, venue and date, then use the identity registry, a candidate CSV or manual rows. Supply roles and credits from the contest. Leave uncertain activation blank for nominated or unconfirmed players. Match Centre exports the corrected example CSV.

## Features, models and uncertainty

Both history engines use eligible historical observations from strictly earlier calendar dates. Batting entries come from first appearance as batter or non-striker, including opener midpoint handling. Bowling workload uses legal balls in fixed over bands and excludes super overs. Role-usage features summarize observed behavior. Official fantasy roles are supplied externally.

The original partition through 2022 was used for fitting and preprocessing. Early 2023 selected the fantasy model family and feature set, late 2023 calibrated residual quantiles, and 2024 provided development evaluation. The frozen direct models are XGBoost with 350 trees, depth 3, learning rate 0.03 and seed 42. The [frozen manifest](artifacts/final_evaluation_v1/manifest.json) lists full parameters and artifact digests.

The two models use the conservative run-out bound and highest wicket-haul tier. The non-bowler scenario adds role-dependent duck and strike-rate adjustments. Historical lineup and substitute bonuses are excluded. Additive late-2023 residual P10/P50/P90 offsets provide conditional predictive intervals. Intervals have constant width within each scenario and their future coverage can drift. See the [scoring contract](artifacts/fantasy_v1/scoring_contract.json).

## Optimization formulation

For player (i), let (x_i,c_i,v_i) be binary roster, captain and vice-captain decisions. With expected points (p_i) and captain multipliers (m_c,m_v), the objective is

```text
maximize Σ pᵢ[xᵢ + (m_c − 1)cᵢ + (m_v − 1)vᵢ]
```

The solver fixes roster size, constrains total credit cost and official role counts, caps each franchise and enforces locks and exclusions. The captain and vice-captain counts each equal one, with (c_i + v_i le x_i). Adjusted mode uses (p_i = P(	ext{activation}_i) E[	ext{points}_i mid 	ext{activation}_i]) and excludes players whose probability is unknown. Conditional mode ranks expected points given activation. Alternatives add overlap constraints against each prior roster and enforce appearance caps sequentially.

## Final holdout results

The evaluator used 3,542 eligible player-match rows across 148 matches from March 2025 through May 2026. Every calendar date was predicted before its outcomes were loaded. Earlier completed dates updated history only. Both scenarios use the same retrospective pool.

| Scenario | MAE | RMSE | Bias | Within-match Spearman | Top-five precision/recall | P10–P90 coverage |
|---|---:|---:|---:|---:|---:|---:|
| Bowler | 33.70 | 42.93 | −0.27 | 0.221 | 32.84% | 80.63% |
| Non-bowler | 34.76 | 44.25 | −0.65 | 0.222 | 32.84% | 80.49% |

The direct model improved bowler-scenario MAE by 0.74 points against the historical mean, with a paired 95% match-bootstrap interval of **0.43–1.07 points**. Exact random top-five precision was 20.90%. A partial V1 count-based score had lower MAE against the full target, while the direct model had lower RMSE and higher within-match Spearman. See the [scientific evaluation notes](docs/final_evaluation_v1.md) and [aggregate report](artifacts/final_evaluation_v1/evaluation.json).

## Reproducibility and limitations

The frozen evaluation commands create files exclusively. Use a separate prepared workspace when reproducing the bundle to keep its completed evaluation immutable.

```bash
PYTHONPATH=src:. .venv/bin/python -m scripts.evaluate_frozen_fantasy_v1 freeze
PYTHONPATH=src:. .venv/bin/python -m scripts.evaluate_frozen_fantasy_v1 evaluate
```

The freeze records model and source fingerprints and the full evaluation plan. The evaluator checks the fingerprints before processing the reserved data. Run the [scoped regression runner](scripts/run_crickpredict_regressions_v2.py) to preserve the original legacy suite's dataset boundaries.

```bash
PYTHONPATH=src:. .venv/bin/python -m scripts.run_crickpredict_regressions_v2
```

Historical eligibility is reconstructed after matches. Verified historical pre-match pools, official roles, credits, substitute nominations and activation probabilities remain unavailable. The project has no official-rule historical contest backtest, live feed or dependence model for joint lineup risk. Future work includes verified contest inputs, a release-ready data bootstrap, stronger probabilistic calibration and prospective candidate-pool evaluation.
