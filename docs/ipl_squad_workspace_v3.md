# IPL squad workspace V3

V3 supports all ten IPL franchises and keeps the predictive and optimization artifacts from V2 frozen. Current labels are used in the workspace. Historical Royal Challengers Bangalore, Delhi Daredevils and Kings XI Punjab labels are normalized to Royal Challengers Bengaluru, Delhi Capitals and Punjab Kings. Defunct franchises such as Gujarat Lions and Deccan Chargers remain distinct. The prediction adapter uses the matching fitted categorical label where available.

## Local launch

Run from the repository root and open `http://127.0.0.1:8501`.

```bash
PYTHONPATH=src:. .venv/bin/python -m streamlit run app/crickpredict_dashboard_v3.py \
  --server.headless true --server.address 127.0.0.1 --server.port 8501 \
  --browser.gatherUsageStats false --theme.base dark --theme.backgroundColor '#090F19' \
  --theme.secondaryBackgroundColor '#131E2C' --theme.textColor '#EDF5FF' \
  --theme.primaryColor '#C8F469'
```

1. Choose two franchises, the season, match date and venue, or import a source-attributed fixture schedule.
2. Load suggested squads. Select the desired rows and add them in bulk, or upload a candidate CSV.
3. Bulk-mark confirmed players and nominated substitutes. Supply official fantasy roles and credits. Enter activation probabilities where known.
4. Generate player predictions or optimize an XI using adjusted points. Team Builder provides the full contest settings, conditional mode and the franchise-distribution chart.

The MI–RCB pilot uses historical context and identities from 11 April 2024. Its roster subset, roles, credits, availability and probabilities are illustrative. The current frozen models support application dates from 2024 onward. The fixture data and historical suggestions are distinct from any official live lineup.

## Squad provenance and temporal rules

Historical hints use development records, through 2024, from dates strictly before the selected match. Recency favors appearances in the latest available season and the preceding calendar season. The last known franchise is computed across all teams before filtering the selected pair, so a recorded transfer out of the pair removes the old assignment. A hint cannot establish a player's current contract or availability. Future fixtures can require newer information than this historical development snapshot provides.

For verified squad information, download the reference template and supply:

| Column | Meaning |
|---|---|
| `season` | Four-digit IPL calendar season |
| `team` | Franchise name or recognized alias |
| `player_id`, `player_name` | Stable identity and display name. Use the existing registry ID when available. A new stable ID supports cold starts. |
| `published_on` | Source publication date, which must be strictly before the match date for the row to be used |
| `effective_from` | Inclusive first date of the assignment |
| `effective_until` | Exclusive end date. Leave blank for an open assignment. |
| `source` | Citation or reference description checked by the importer |

Close the prior effective interval when recording a transfer. A known reference entry supersedes historical hints for that identity, and an expired assignment suppresses a stale historical suggestion. A reference may be partial, so other candidates still retain their separate historical provenance. Uploading a fixture schedule also accepts optional toss winner and decision for display.

The app stores confirmed imports as separate immutable, content-addressed JSON versions under `data/reference/ipl_squads_v1/`. Each version retains its source fields and local import timestamp. Keep user-imported reference files out of a public commit unless reviewed and approved.

## Provider status

The official IPL publishes fixture and squad documents. Cricsheet publishes match files and CricAPI documents an API-key-based free tier with fantasy access listed in trial mode. No permitted free integration was verified for dependable coverage of upcoming fixtures, squad assignments, tosses and confirmed lineups together. V3 therefore uses manually entered information, user-supplied fixture and candidate CSVs, and dated squad snapshots. It makes no automated external requests. [Official IPL schedule example](https://documents.iplt20.com/bcci/documents/1774332251856_1773233174530_TATA-IPL-Schedule-2026.pdf) · [Cricsheet downloads](https://cricsheet.org/downloads/) · [Cricket Data plans](https://cricketdata.org/pricing/)

## Verification

The integration suite covers all 45 unordered franchise pairings with clearly labelled hypothetical contest inputs and a mixture of prior registry identities and cold starts. Each test exercises both real prediction and MILP optimization, then deliberately supplies a too-small pool to verify the infeasibility response.

```bash
PYTHONPATH=src:. .venv/bin/python -m scripts.run_crickpredict_regressions_v2
```
