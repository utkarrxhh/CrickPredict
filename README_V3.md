# CrickPredict V3

**IPL fantasy player forecasting, uncertainty visualization, and constrained lineup optimization.** CrickPredict turns a user-supplied match pool into scenario-specific fantasy projections and a feasible XI. The portfolio release combines an IPL-wide Streamlit dashboard with a frozen walk-forward evaluation and a separately provisioned runtime bundle.

**[Live Demo](https://crickpredict-ai.streamlit.app/)**

![CrickPredict V3 overview with the Mumbai–Bengaluru pilot](docs/screenshots_v3/01-overview.png)

## What it demonstrates

- **Temporal feature engineering** across 1,243 historical matches and 816 registered player identities, with 112 original and 48 advanced numerical features.
- **League-wide integration** for Chennai Super Kings, Mumbai Indians, Royal Challengers Bengaluru, Kolkata Knight Riders, Gujarat Titans, Lucknow Super Giants, Rajasthan Royals, Sunrisers Hyderabad, Delhi Capitals, and Punjab Kings. Prediction and optimization tests exercise all 45 unordered pairings.
- **Separate forecasting and availability.** Two frozen XGBoost models estimate conditional fantasy points under bowler and non-bowler scenarios. Manually supplied activation probabilities produce an adjusted mean.
- **Binary optimization** of player selection and captaincy under versioned budget, role, and franchise constraints.

## Cloud acceptance

The public Streamlit Community Cloud deployment on `deployment/v3.0.1` at commit `6c32242` passed these checks:

- Anonymous visitors opened the dashboard without signing in.
- The historical Mumbai Indians–Royal Challengers Bengaluru pilot produced 22 player predictions and an optimal Fantasy XI displaying 693.72 projected points.
- The original 91-credit session retained its lineup while a separate incognito session with a 100-credit budget produced 707.71 projected points using 94 credits.
- Three alternative lineups were generated and the frozen model analytics rendered.
- The post-reboot replay regenerated predictions and the same displayed optimization objective.

The deployment uses historical or manually supplied fixtures and squads. The MI–RCB replay uses illustrative roles, credits and availability assumptions.

## Dashboard tour

| Screen | What to inspect |
|---|---|
| [Overview](docs/screenshots_v3/01-overview.png) | Start the illustrative Mumbai–Bengaluru replay |
| [Match Centre](docs/screenshots_v3/02-match-centre.png) | Select a fixture and build a pool using dated historical hints or a source-attributed squad import |
| [Player Predictions](docs/screenshots_v3/03-player-predictions.png) | Compare conditional and participation-adjusted means, then open the [Conditional intervals tab](docs/screenshots_v3/04-conditional-uncertainty.png) for the median and P10–P90 interval |
| [Fantasy Team Builder](docs/screenshots_v3/05-optimized-fantasy-xi.png) | Inspect the selected players, captaincy, credits, and franchise balance |
| [Alternative Lineups](docs/screenshots_v3/06-alternative-lineups.png) | Compare sequential alternatives and exposure |
| [Model Analytics](docs/screenshots_v3/07-final-model-analytics.png) | Compare baselines and match-bootstrap intervals on the frozen holdout |
| Player Explorer | Review a registered player's batting and bowling form in historical development matches |

## Architecture

```mermaid
flowchart LR
    H[Cricsheet match history and player IDs] --> F[Strictly earlier-date feature engines]
    P[Manual pool, fixture CSV or dated squad reference] --> F
    F --> M[Frozen bowler and non-bowler XGBoost models]
    M --> R[Conditional means and residual quantiles]
    A[User-supplied activation probabilities] --> U[Participation-adjusted expected points]
    R --> U
    U --> O[SciPy / HiGHS MILP with joint captaincy]
    O --> D[Streamlit comparison and lineup views]
    H --> E[Separate frozen walk-forward evaluator]
    E --> D
```

### Features and scoring

The original engine uses prior IPL history, venue and opponent context. Advanced features add batting-entry position, fixed over-band workloads, exponentially weighted form and historical usage. The engines exclude same-day observations and future data from each prediction. Regular innings exclude super overs. Observed usage does not assign an official fantasy role.

Both direct models use a highest wicket-haul tier and conservative run-out attribution. The non-bowler scenario also uses duck and strike-rate adjustments. The reconstructed targets exclude unverified starting XI and substitute bonuses. The frozen configuration records the full definitions, training partition, model parameters and artifact fingerprints. [Scoring contract](artifacts/fantasy_v1/scoring_contract.json) · [Frozen manifest](artifacts/final_evaluation_v1/manifest.json)

### Uncertainty and optimization

Late-2023 residual P10, P50 and P90 offsets produce noncrossing conditional predictive quantiles. Width is constant within each scenario. The adjusted mean multiplies conditional performance by a known activation probability. Players with unknown activation remain visible and are excluded from adjusted optimization until a probability is supplied.

For binary selection, captain and vice-captain decisions `xᵢ, cᵢ, vᵢ`, the objective is:

```text
maximize Σ pᵢ [xᵢ + (captain_multiplier − 1)cᵢ + (vice_multiplier − 1)vᵢ]
```

The MILP constrains roster size, credits, role counts, franchise limits, exclusions, and locks. The captain and vice-captain must be distinct selected players. The portfolio solver generates alternatives sequentially with overlap and exposure constraints. Marginal player intervals do not measure joint lineup risk.

## Final chronological holdout

The original models were fitted through 2022, selected using 2023 development outcomes, and evaluated in 2024 before the final protocol was frozen. The final holdout covers **148 matches and 3,542 eligible player-match rows** in 2025–2026. All predictions for a calendar date were generated before that date’s outcomes were read. Earlier completed dates updated history only.

| Method | Bowler MAE / RMSE | Non-bowler MAE / RMSE | Bowler / non-bowler Spearman |
|---|---:|---:|---:|
| Direct XGBoost V2 | **33.70 / 42.93** | **34.76 / 44.25** | **0.221 / 0.222** |
| Historical mean | 34.43 / 43.77 | 35.50 / 45.05 | 0.180 / 0.182 |
| Recent form | 36.12 / 46.47 | 37.18 / 47.83 | 0.158 / 0.161 |
| V1 HGB partial component score | 33.40 / 43.22 | 34.39 / 44.61 | 0.186 / 0.186 |

**32.84% is mean within-match top-five player-identification precision in both scoring scenarios.** It measures overlap between predicted and realized top-five players. It is not match-winning accuracy. Exact random top-five precision was 20.90%. Conditional 80% intervals covered **80.63%** and **80.49%** of outcomes.

These results use **retrospectively eligible candidate pools and reconstructed scoring scenarios**. They do not establish performance on verified pre-match pools or official historical contests. The V1 partial score had lower MAE, while direct V2 had lower RMSE and better rank correlation. [Aggregate results](artifacts/final_evaluation_v1/evaluation.json) · [Metrics, confidence intervals and caveats](docs/final_evaluation_v1.md)

## Install and run

Use **Python 3.13** from the repository root. The pinned runtime file is separate from development and plotting dependencies. Apple Silicon and Debian Linux AMD64 under Rosetta passed the hosted smoke. The public deployment passed the cloud acceptance checks above. The Mac XGBoost wheel dynamically links OpenMP, so a fresh Mac needs a compatible `libomp` runtime.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r deploy/requirements.txt
```

### Provision the artifacts

The hosted entry point requires the exact archive listed in the [runtime manifest](release/runtime-v3.json). While it remains private, obtain it through an approved channel. The versioned asset and Community Cloud settings are documented in the [deployment runbook](docs/release_deployment_v3.md). To provision an isolated local checkout, run:

```bash
.venv/bin/python -m deploy.runtime_v3 install /path/to/approved-runtime.zip
```

The installer checks the pinned archive and every payload file before publishing a checksum-versioned cache. The bundle contains projections for 1,095 development matches, frozen fantasy artifacts, attribution notices and aggregate reports. The separate player projection contains 816 identities, including 74 absent from development player-match statistics. See the [deployment guide](docs/release_deployment_v3.md) and [runtime distribution notice](docs/runtime_distribution_notice_v3.md).

### Launch locally

```bash
.venv/bin/python -m streamlit run deploy/streamlit_app.py \
  --server.headless true --server.address 127.0.0.1 --server.port 8501 \
  --browser.gatherUsageStats false --theme.base dark --theme.backgroundColor '#090F19' \
  --theme.secondaryBackgroundColor '#131E2C' --theme.textColor '#EDF5FF' \
  --theme.primaryColor '#C8F469'
```

Open `http://127.0.0.1:8501`. Choose **Load MI–RCB example**, then **Load suggested squads** or **Generate optimized Fantasy XI**. The historical match context and player identities are real. The sample roles, credits, availability and probabilities are illustrative. The hosted entry point keeps uploaded squad references in the current session. For persistent local reference snapshots, use the native V3 entry point described in the [workspace guide](docs/ipl_squad_workspace_v3.md).

### Test

After provisioning only the approved runtime bundle, run:

```bash
.venv/bin/python -m deploy.smoke_v3 --archive /path/to/approved-runtime.zip
```

For the complete regression suite, use an isolated test checkout with metadata-preserving copies of the approved research datasets and experiment artifacts. Set `CRICKPREDICT_TEST_ARCHIVE` to the private candidate to include the hosted runtime security tests. The compact runtime omits research-only preservation fixtures. The [Linux test scope](docs/release_deployment_v3.md#linux-test-scope) lists the exact research-dependent exclusions and their rationale.

```bash
.venv/bin/python -m pip install --only-binary=:all: -r deploy/requirements-dev.txt
PYTHONPATH=src:. .venv/bin/python -m scripts.run_crickpredict_regressions_v2
```

## Attribution and limitations

IPL match data and player identities come from Cricsheet and the Cricsheet People Register. The checked source archive and register use the **Open Data Commons Attribution License 1.0**. Project-owned source code is available under the [MIT License](LICENSE). [Cricsheet license](https://cricsheet.org/licensing/) · [People Register](https://cricsheet.org/register/) · [Repository attribution](data/reference/cricsheet_register/ATTRIBUTION.md) · [Release licensing review](docs/release_licensing_v3.md)

Upcoming match context and squad information are entered manually or imported. Historical squad suggestions reflect prior appearances, not verified current membership. The project has no automated live IPL feed or official historical credits. Future work includes prospective candidate-pool evaluation, approved fixture and lineup adapters, player-specific calibration and a joint lineup risk model.

See the [release inventory and staging plan](docs/release_inventory_v3.md) and [hosting guide](docs/release_deployment_v3.md).
