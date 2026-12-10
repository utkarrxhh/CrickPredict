# CrickPredict V3 runtime distribution notice

**Status.** Owner authorization is recorded. Local Linux AMD64 validation under Rosetta is complete. The archive remains private pending separate publication direction. This notice does not authorize an upload, release, or deployment.

## Owner authorization

On 2026-12-11, Utkarsh Rai authorized public redistribution of the exact 996,696-byte CrickPredict compact runtime archive identified by SHA-256 `bc285ab88fdd0d005e5b2193db56c2e3185b441d6aa8cc9be48cf3839195f04a`.

The authorization covers the six derived Parquet projections under applicable ODC-By 1.0 terms, including the 816-player identity projection and its 74 identities absent from development player-match statistics. It covers the exact frozen `primary.joblib`, `non_bowler.joblib`, and `preprocessor.joblib` files. Project-owned feature schemas, manifests, evaluation reports, and scoring contracts carry the [MIT License](../LICENSE), Copyright (c) 2026 Utkarsh Rai. The fitted snapshots have exact-archive redistribution authorization. The owner did not specify a separate MIT grant for those snapshots.

The authorization requires preservation of third-party terms, attribution, and original notices. Its exclusions are original datasets, full player registry files, holdout match-level records, unrelated models, third-party trademarks, and publisher materials. The [runtime manifest](../release/runtime-v3.json) identifies the approved bytes. Its private-candidate designation records the current distribution status.

## Contents and terms

| Bundle component | Terms and provenance |
|---|---|
| `data/processed/deliveries.parquet` and `innings.parquet` | Selected fields from Cricsheet IPL JSON covering 260,920 deliveries and 2,217 innings. Preserve ODC-By 1.0 and the Cricsheet notices. |
| `data/processed/matches.parquet` and `match_temporal_split.parquet` | Match context and project-assigned partitions for 1,095 Cricsheet IPL matches, comprising 950 training and 145 validation matches. Preserve ODC-By 1.0 for the combined projections. |
| `data/processed/player_match_stats.parquet` | 24,538 development player-match rows derived from Cricsheet data. Preserve ODC-By 1.0 and attribution. |
| `data/processed/players.parquet` | Cricsheet-derived projection of 816 player IDs and canonical names. The 74 identities outside development player-match statistics occur in original holdout statistics. This table contains only IDs and names. Preserve credit for Cricsheet IPL data and the People Register. |
| `data/processed/final_feature_schema.json` and `bundle_manifest.json` | Project-owned schema and bundle inventory under MIT. |
| `artifacts/fantasy_v1/{primary,non_bowler,preprocessor}.joblib` | Owner-authorized frozen snapshots. The inspected XGBoost boosters use 229 encoded inputs and contain no stored feature names, native categorical features, or booster attributes. The fitted preprocessor carries Cricsheet-derived venue, team, and opponent vocabularies. Preserve Cricsheet attribution for those vocabularies. XGBoost, scikit-learn, and joblib retain their respective software licenses. Load the snapshots only after verifying the archive against the pinned manifest. |
| `artifacts/fantasy_v1/{evaluation,manifest,scoring_contract,uncertainty}.json`, `artifacts/final_evaluation_v1/{evaluation,manifest}.json`, and `artifacts/v2_experiments/evaluation.json` | MIT applies to project-owned methodology, manifests, calibration, and aggregate reports. Preserve attribution for derived results and the frozen evaluation provenance. The scoring contract contains project-authored scenario descriptions, numerical weights, and a dated configuration reference. The original publisher page, artwork, and logos are outside the archive. |
| `data/attribution/{cricsheet_ipl_LICENSE.txt,cricsheet_ipl_source.txt,cricsheet_register_ATTRIBUTION.md}` | Keep these three original notices verbatim. |

The archive review reproduced all six Parquet members byte for byte from the research sources, checked all 20 payload files against the pinned manifest, and matched the three notices to their source files. The five match-indexed projections contain none of the 148 holdout match IDs. The holdout report is aggregate.

## Attribution to display

Contains information from [Cricsheet IPL match data](https://cricsheet.org/matches/) and the [Cricsheet People Register](https://cricsheet.org/register/), made available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). Credit: Cricsheet and its contributors. CrickPredict projects selected match and player fields, assigns development partitions, and produces historical features, reconstructed scoring scenarios, and model predictions. [Cricsheet licensing](https://cricsheet.org/licensing/)

CrickPredict is an independent project. The [Dream11 scoring reference](https://www.dream11.com/games/fantasy-cricket/how-to-play) identifies the methodology source. CrickPredict's scoring scenarios are illustrative. Publisher materials and third-party marks retain their applicable rights.

## Publication handoff

Follow the publication and hosted acceptance sequence in the [deployment runbook](release_deployment_v3.md). Keep the approved ZIP byte-for-byte intact. When publication is separately directed, include this notice and the linked MIT license with the release documentation, retain the bundled original notices, and display Cricsheet and ODC-By attribution alongside the hosted outputs. Verify the checksum served by the release endpoint against the manifest before enabling the downloader.
