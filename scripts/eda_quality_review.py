import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data/processed"
OUT = DATA / "eda"

matches = pd.read_parquet(DATA / "matches.parquet")
innings = pd.read_parquet(DATA / "innings.parquet")
deliveries = pd.read_parquet(DATA / "deliveries.parquet")

print("========== REFINED EDA QUALITY REVIEW ==========")

# 1. Normalise historical franchise names.
aliases = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Kings XI Punjab": "Punjab Kings",
    "Delhi Daredevils": "Delhi Capitals",
    "Rising Pune Supergiants": "Rising Pune Supergiant"
}

matches["winner_canonical"] = matches["winner"].replace(aliases)

team_games = []

for column in ["team_1", "team_2"]:
    temporary = matches[
        ["match_id", column, "winner_canonical"]
    ].copy()

    temporary = temporary.rename(columns={column: "team"})
    temporary["team"] = temporary["team"].replace(aliases)
    temporary["decided"] = temporary["winner_canonical"].notna()
    temporary["won"] = (
        temporary["team"] == temporary["winner_canonical"]
    )

    team_games.append(temporary)

team_games = pd.concat(team_games, ignore_index=True)

team_summary = (
    team_games.groupby("team")
    .agg(
        matches_played=("match_id", "nunique"),
        decided_matches=("decided", "sum"),
        wins=("won", "sum")
    )
    .reset_index()
)

team_summary["matches_without_winner"] = (
    team_summary["matches_played"]
    - team_summary["decided_matches"]
)

team_summary["win_percentage_decided"] = (
    100 * team_summary["wins"]
    / team_summary["decided_matches"].replace(0, pd.NA)
)

team_summary = team_summary.sort_values(
    ["wins", "matches_played"],
    ascending=False
)

team_summary.to_csv(
    OUT / "team_summary_canonical.csv",
    index=False
)

print("\n1. CANONICAL FRANCHISE SUMMARY")
print(team_summary.round(2).to_string(index=False))

print("\nHistorical aliases normalised:")
for old, new in aliases.items():
    print(f"{old} -> {new}")


# 2. Investigate matches without a recorded winner.
missing_winners = matches[matches["winner"].isna()].copy()

print("\n2. MATCHES WITHOUT A RECORDED WINNER")
print("Count:", len(missing_winners))

print("\nOutcome result categories:")
print(
    missing_winners["result"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nOutcome method categories:")
print(
    missing_winners["outcome_method"]
    .value_counts(dropna=False)
    .to_string()
)

outcome_details = missing_winners[
    [
        "match_id", "season", "match_date",
        "team_1", "team_2", "result",
        "outcome_method", "outcome_json"
    ]
]

outcome_details.to_csv(
    OUT / "matches_without_winner.csv",
    index=False
)


# 3. Inspect missing city metadata.
missing_city = matches[matches["city"].isna()]

print("\n3. MISSING CITY METADATA")
print("Matches without city:", len(missing_city))

if not missing_city.empty:
    print(
        missing_city.groupby("venue")
        .size()
        .sort_values(ascending=False)
        .to_string()
    )


# 4. Inspect innings-level penalties.
innings["innings_penalty_total"] = (
    innings["penalty_runs_pre"].fillna(0)
    + innings["penalty_runs_post"].fillna(0)
)

innings["corrected_innings_runs"] = (
    innings["runs_from_deliveries"]
    + innings["innings_penalty_total"]
)

penalty_innings = innings[
    innings["innings_penalty_total"] > 0
]

penalty_summary = {
    "innings_with_penalties": len(penalty_innings),
    "pre_penalty_runs": int(innings["penalty_runs_pre"].sum()),
    "post_penalty_runs": int(innings["penalty_runs_post"].sum()),
    "total_innings_penalty_runs": int(
        innings["innings_penalty_total"].sum()
    ),
    "original_delivery_runs": int(
        innings["runs_from_deliveries"].sum()
    ),
    "corrected_total_runs": int(
        innings["corrected_innings_runs"].sum()
    )
}

print("\n4. INNINGS-LEVEL PENALTY REVIEW")
print(json.dumps(penalty_summary, indent=2))

innings[
    [
        "match_id",
        "innings_number",
        "runs_from_deliveries",
        "penalty_runs_pre",
        "penalty_runs_post",
        "corrected_innings_runs"
    ]
].to_csv(
    OUT / "innings_score_reconciliation.csv",
    index=False
)


# 5. Understand when target information is available.
target_coverage = (
    innings.groupby(
        ["innings_number", "super_over"],
        dropna=False
    )
    .agg(
        innings_count=("match_id", "count"),
        target_runs_available=("target_runs", "count"),
        target_overs_available=("target_overs", "count")
    )
    .reset_index()
)

target_coverage.to_csv(
    OUT / "target_coverage_by_innings.csv",
    index=False
)

print("\n5. TARGET INFORMATION COVERAGE")
print(target_coverage.to_string(index=False))


# 6. Reconcile delivery extras.
extra_columns = [
    "wides", "noballs", "byes",
    "legbyes", "penalty_extras"
]

extra_components = int(deliveries[extra_columns].sum().sum())

extra_difference = int(
    deliveries["total_runs"].sum()
    - deliveries["batter_runs"].sum()
)

extras_check = {
    "sum_of_extra_components": extra_components,
    "delivery_runs_minus_batter_runs": extra_difference,
    "reconciles": extra_components == extra_difference
}

print("\n6. EXTRAS RECONCILIATION")
print(json.dumps(extras_check, indent=2))

if not extras_check["reconciles"]:
    raise ValueError("Extras reconciliation failed.")


# 7. Save machine-readable review.
report = {
    "historical_team_aliases": aliases,
    "canonical_team_count": int(team_summary["team"].nunique()),
    "matches_without_winner": len(missing_winners),
    "missing_city_matches": len(missing_city),
    "innings_penalties": penalty_summary,
    "target_coverage": target_coverage.to_dict("records"),
    "extras_reconciliation": extras_check
}

report_path = OUT / "eda_quality_review.json"

report_path.write_text(
    json.dumps(report, indent=2, default=str),
    encoding="utf-8"
)

print("\n========== REVIEW SUCCESSFUL ==========")
print("Canonical team report saved.")
print("Missing winner report saved.")
print("Innings score reconciliation saved.")
print("Target coverage report saved.")
print("Quality review:", report_path)
