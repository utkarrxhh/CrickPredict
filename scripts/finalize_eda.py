import pandas as pd
from pathlib import Path
import json

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data/processed"
OUT = DATA / "eda"

matches = pd.read_parquet(DATA / "matches.parquet")

print("========== FINAL FRANCHISE ANALYSIS ==========")

# Historical names belonging to the same franchise
aliases = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Kings XI Punjab": "Punjab Kings",
    "Delhi Daredevils": "Delhi Capitals",
    "Rising Pune Supergiants": "Rising Pune Supergiant"
}

# A team can win through a normal result,
# a Super Over or a bowl-out.
matches["effective_winner"] = (
    matches["winner"]
    .combine_first(matches["eliminator"])
    .combine_first(matches["bowl_out_winner"])
)

matches["effective_winner"] = (
    matches["effective_winner"].replace(aliases)
)

matches["team_1"] = matches["team_1"].replace(aliases)
matches["team_2"] = matches["team_2"].replace(aliases)

# Check every recorded winner belongs to the match.
invalid = matches[
    matches["effective_winner"].notna()
    & ~(
        (matches["effective_winner"] == matches["team_1"])
        | (matches["effective_winner"] == matches["team_2"])
    )
]

if not invalid.empty:
    raise ValueError(
        "Found match winners that do not belong to either team."
    )

# Generate one appearance per team per match.
team_rows = []

for column in ["team_1", "team_2"]:

    temp = matches[
        ["match_id", column, "effective_winner"]
    ].copy()

    temp = temp.rename(columns={column: "team"})

    temp["decided"] = temp["effective_winner"].notna()

    temp["won"] = (
        temp["team"] == temp["effective_winner"]
    )

    team_rows.append(temp)

team_games = pd.concat(team_rows, ignore_index=True)

summary = (
    team_games.groupby("team")
    .agg(
        matches_played=("match_id", "nunique"),
        decided_matches=("decided", "sum"),
        wins=("won", "sum")
    )
    .reset_index()
)

summary["undecided_matches"] = (
    summary["matches_played"] - summary["decided_matches"]
)

summary["losses"] = (
    summary["decided_matches"] - summary["wins"]
)

summary["win_percentage"] = (
    100 * summary["wins"]
    / summary["decided_matches"].replace(0, pd.NA)
)

summary = summary.sort_values(
    ["wins", "win_percentage"],
    ascending=False
)

# Identify how a match was decided.
def decision_source(row):
    if pd.notna(row["winner"]):
        return "Regular winner"
    if pd.notna(row["eliminator"]):
        return "Super Over"
    if pd.notna(row["bowl_out_winner"]):
        return "Bowl-out"
    return "No recorded winning team"

matches["decision_source"] = matches.apply(
    decision_source, axis=1
)

# Export detailed reports.
summary.to_csv(
    OUT / "team_summary_final.csv",
    index=False
)

matches[
    [
        "match_id", "season", "match_date",
        "team_1", "team_2",
        "result", "winner", "eliminator",
        "bowl_out_winner", "effective_winner",
        "decision_source"
    ]
].to_csv(
    OUT / "final_match_outcomes.csv",
    index=False
)

unresolved = matches[
    matches["effective_winner"].isna()
]

unresolved.to_csv(
    OUT / "unresolved_match_outcomes.csv",
    index=False
)

# Final aggregate validation.
total_matches = len(matches)
total_appearances = len(team_games)
total_decided = int(summary["decided_matches"].sum() / 1)
total_wins = int(summary["wins"].sum())

assert total_appearances == 2 * total_matches
assert total_wins == matches["effective_winner"].notna().sum()
assert total_decided == 2 * total_wins

assert summary["team"].nunique() == 15

results = {
    "matches": total_matches,
    "canonical_franchises": int(summary["team"].nunique()),
    "team_match_appearances": total_appearances,
    "decided_matches": total_wins,
    "unresolved_matches": len(unresolved),
    "super_over_wins": int(
        (matches["decision_source"] == "Super Over").sum()
    ),
    "bowl_out_wins": int(
        (matches["decision_source"] == "Bowl-out").sum()
    ),
    "regular_wins": int(
        (matches["decision_source"] == "Regular winner").sum()
    )
}

(OUT / "final_eda_validation.json").write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("\nCORRECTED FRANCHISE STATISTICS")
print(summary.round(2).to_string(index=False))

print("\nMATCH OUTCOME BREAKDOWN")
print(json.dumps(results, indent=2))

print("\nUNRESOLVED OUTCOMES")
print(
    unresolved["result"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nFINAL VALIDATION: ALL CHECKS PASSED")
