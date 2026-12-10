# Final scientific evaluation

The [manifest](../artifacts/final_evaluation_v1/manifest.json) was written before reserved outcomes were opened. Its SHA-256 is `297294a2dfac905a0d1ff6f86a84a8ac47c904aebc3de55b3bebe536ec76a9b8`. The run verified pinned models, preprocessing, scoring, calibration, schema and implementation file hashes. The mixed-split Parquet inputs were fingerprinted by size and modification time without reading outcome content during the freeze.

## Temporal and cohort design

The two direct XGBoost V2 models were fit through 2022, selected in 2023 and calibrated on the late-2023 block. All 148 holdout matches were evaluated from 22 March 2025 to 31 May 2026 across 124 chronological calendar-date batches. All candidate rows for a date were predicted together. Only then did the evaluator read and join that date's outcomes and extend the available history. The models, preprocessing and calibration stayed frozen.

The cohort contains 3,542 eligible player-match rows and 26 excluded ineligible rows. It uses the original retrospective eligibility reconstruction. The V1 comparison reuses six trained HGB count models and linear scoring for the supported components. A direct V1 fantasy model was not previously saved. V1 partial-score comparisons against the full target and against the matching partial target appear separately in the [report](../artifacts/final_evaluation_v1/evaluation.json). Historical mean and recent form use the same fantasy scoring scenario as the direct model.

## Results and interpretation

| Scenario | Method | MAE | RMSE | Bias | Spearman | Top-five P/R | Realized points per top-five pick |
|---|---|---:|---:|---:|---:|---:|---:|
| Bowler | Direct V2 | 33.70 | 42.93 | −0.27 | 0.221 | 32.84% | 62.04 |
| Bowler | Historical mean | 34.43 | 43.77 | +0.58 | 0.180 | 28.51% | 56.98 |
| Bowler | Recent form | 36.12 | 46.47 | +0.72 | 0.158 | 28.51% | 57.08 |
| Bowler | V1 partial | 33.40 | 43.22 | −3.06 | 0.186 | 31.35% | 61.19 |
| Bowler | Random expectation | — | — | — | 0.000 | 20.90% | 46.65 |
| Non-bowler | Direct V2 | 34.76 | 44.25 | −0.65 | 0.222 | 32.84% | 63.14 |
| Non-bowler | Historical mean | 35.50 | 45.05 | +0.40 | 0.182 | 28.65% | 58.68 |
| Non-bowler | Recent form | 37.18 | 47.83 | +0.70 | 0.161 | 29.46% | 58.37 |
| Non-bowler | V1 partial | 34.39 | 44.61 | −4.05 | 0.186 | 31.76% | 63.01 |
| Non-bowler | Random expectation | — | — | — | 0.000 | 20.90% | 47.64 |

Player MAE, RMSE and bias are row-weighted. Spearman uses average ranks and excludes constant vectors. Top-five ties use ascending player ID and each match is weighted equally. The random benchmark uses the expected overlap of uniform selections in each match and the eligible pool mean for realized points. Experience-stratified ranking compares players within the same experience stratum and match.

Two thousand paired match-bootstrap replicates measure sampling variation over matches, with seed 42. Direct-model MAE intervals were 32.82–34.51 for the bowler scenario and 33.87–35.60 for the non-bowler scenario. The paired difference in direct minus historical-mean MAE was −1.07 to −0.43 and −1.08 to −0.43 points, respectively. Direct minus V1 partial MAE intervals favored the partial comparison by 0.13–0.47 and 0.19–0.54 points. The direct model ranked players better by Spearman in both cases. The paired top-five comparison against V1 partial remained inconclusive in both scenarios.

The 80% conditional intervals covered 80.63% and 80.49% of holdout outcomes with average widths of 106.16 and 109.96 points. Coverage intervals were 79.18%–82.11% and 79.08%–82.00%. They are match-bootstrap summaries for this evaluation, not guarantees of future coverage or estimates of joint team risk.
