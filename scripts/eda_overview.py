import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data/processed"
OUT = DATA / "eda"
FIGURES = BASE / "docs/eda_figures"

OUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

print("========== CRICKPREDICT EDA ==========")

matches = pd.read_parquet(DATA / "matches.parquet")
innings = pd.read_parquet(DATA / "innings.parquet")
deliveries = pd.read_parquet(DATA / "deliveries.parquet")
wickets = pd.read_parquet(DATA / "wickets.parquet")
players = pd.read_parquet(DATA / "players.parquet")

player_names = dict(zip(
    players["player_id"],
    players["canonical_name"]
))

print("\n1. DATASET OVERVIEW")

datasets = {
    "matches": matches,
    "innings": innings,
    "deliveries": deliveries,
    "wickets": wickets,
    "players": players
}

for name, df in datasets.items():
    print(f"{name}: {len(df):,} rows, {len(df.columns)} columns")


print("\n2. SEASON ANALYSIS")

matches["match_date"] = pd.to_datetime(
    matches["match_date"],
    errors="coerce"
)

season_summary = (
    matches.groupby("season")
    .agg(
        matches=("match_id", "nunique"),
        first_date=("match_date", "min"),
        last_date=("match_date", "max")
    )
    .reset_index()
    .sort_values("first_date")
)

season_summary.to_csv(
    OUT / "season_summary.csv",
    index=False
)

print(season_summary.to_string(index=False))


print("\n3. INNINGS SCORING ANALYSIS")

innings_summary = (
    innings.groupby("super_over")
    .agg(
        innings=("match_id", "count"),
        average_runs=("runs_from_deliveries", "mean"),
        median_runs=("runs_from_deliveries", "median"),
        highest_runs=("runs_from_deliveries", "max"),
        average_legal_balls=("legal_deliveries", "mean")
    )
    .reset_index()
)

innings_summary.to_csv(
    OUT / "innings_summary.csv",
    index=False
)

print(innings_summary.to_string(index=False))


print("\n4. BATTING ANALYSIS")

batting = (
    deliveries.groupby("batter_id")
    .agg(
        runs=("batter_runs", "sum"),
        balls_faced=("wides", lambda x: int((x == 0).sum())),
        fours=("is_four_boundary", "sum"),
        sixes=("is_six_boundary", "sum")
    )
    .reset_index()
)

batting["player_name"] = batting["batter_id"].map(player_names)

batting["strike_rate"] = (
    batting["runs"] / batting["balls_faced"].replace(0, pd.NA)
) * 100

batting = batting.sort_values(
    "runs", ascending=False
)

batting.to_csv(
    OUT / "batting_leaderboard.csv",
    index=False
)

print("\nTOP 15 RUN SCORERS")
print(
    batting.head(15)[
        ["player_name", "runs", "balls_faced",
         "fours", "sixes", "strike_rate"]
    ].round(2).to_string(index=False)
)


print("\n5. BOWLING ANALYSIS")

bowling = (
    deliveries.groupby("bowler_id")
    .agg(
        balls_bowled=("legal_delivery", "sum"),
        batter_runs_conceded=("batter_runs", "sum"),
        wides_conceded=("wides", "sum"),
        noballs_conceded=("noballs", "sum")
    )
    .reset_index()
)

bowling["runs_conceded"] = (
    bowling["batter_runs_conceded"]
    + bowling["wides_conceded"]
    + bowling["noballs_conceded"]
)

bowling["overs"] = bowling["balls_bowled"] / 6

bowling["economy"] = (
    bowling["runs_conceded"]
    / bowling["overs"].replace(0, pd.NA)
)

credited_kinds = [
    "bowled",
    "caught",
    "caught and bowled",
    "lbw",
    "stumped",
    "hit wicket"
]

credited_wickets = wickets[
    wickets["wicket_kind"].isin(credited_kinds)
]

wicket_bowlers = credited_wickets.merge(
    deliveries[
        ["match_id", "innings_number",
         "delivery_sequence", "bowler_id"]
    ],
    on=["match_id", "innings_number", "delivery_sequence"],
    how="left",
    validate="many_to_one"
)

wicket_counts = (
    wicket_bowlers.groupby("bowler_id")
    .size()
    .rename("credited_wickets")
)

bowling = bowling.merge(
    wicket_counts,
    on="bowler_id",
    how="left"
)

bowling["credited_wickets"] = (
    bowling["credited_wickets"].fillna(0).astype(int)
)

bowling["player_name"] = bowling["bowler_id"].map(player_names)

bowling = bowling.sort_values(
    ["credited_wickets", "economy"],
    ascending=[False, True]
)

bowling.to_csv(
    OUT / "bowling_leaderboard.csv",
    index=False
)

print("\nTOP 15 WICKET TAKERS")
print(
    bowling.head(15)[
        ["player_name", "credited_wickets",
         "balls_bowled", "runs_conceded", "economy"]
    ].round(2).to_string(index=False)
)


print("\n6. EXTRAS ANALYSIS")

extra_columns = [
    "wides", "noballs", "byes",
    "legbyes", "penalty_extras"
]

extra_rows = []

for column in extra_columns:
    extra_rows.append({
        "extra_type": column,
        "total_runs": int(deliveries[column].sum()),
        "delivery_count": int((deliveries[column] > 0).sum())
    })

extras_summary = pd.DataFrame(extra_rows)

extras_summary.to_csv(
    OUT / "extras_summary.csv",
    index=False
)

print(extras_summary.to_string(index=False))


print("\n7. DISMISSAL ANALYSIS")

dismissal_summary = (
    wickets.groupby("wicket_kind")
    .size()
    .reset_index(name="dismissals")
    .sort_values("dismissals", ascending=False)
)

dismissal_summary.to_csv(
    OUT / "dismissal_summary.csv",
    index=False
)

print(dismissal_summary.to_string(index=False))


print("\n8. TEAM ANALYSIS")

team_rows = pd.concat([
    matches[["match_id", "team_1"]].rename(
        columns={"team_1": "team"}
    ),
    matches[["match_id", "team_2"]].rename(
        columns={"team_2": "team"}
    )
])

team_summary = (
    team_rows.groupby("team")
    .agg(matches_played=("match_id", "nunique"))
    .reset_index()
)

wins = (
    matches.dropna(subset=["winner"])
    .groupby("winner")
    .size()
    .rename("wins")
)

team_summary = team_summary.merge(
    wins,
    left_on="team",
    right_index=True,
    how="left"
)

team_summary["wins"] = team_summary["wins"].fillna(0).astype(int)

team_summary["win_percentage"] = (
    team_summary["wins"] / team_summary["matches_played"] * 100
)

team_summary = team_summary.sort_values(
    "matches_played", ascending=False
)

team_summary.to_csv(
    OUT / "team_summary.csv",
    index=False
)

print(team_summary.round(2).to_string(index=False))


print("\n9. DATA COMPLETENESS")

important_fields = {
    "matches": [
        "season", "match_date", "venue", "city",
        "toss_winner", "toss_decision", "winner"
    ],
    "innings": [
        "batting_team", "super_over",
        "target_runs", "target_overs"
    ]
}

missingness = []

for table_name, columns in important_fields.items():

    df = datasets[table_name]

    for column in columns:

        missing = df[column].isna().sum()

        missingness.append({
            "table": table_name,
            "column": column,
            "missing_values": int(missing),
            "missing_percentage": round(
                missing / len(df) * 100, 3
            )
        })

missingness_df = pd.DataFrame(missingness)

missingness_df.to_csv(
    OUT / "metadata_missingness.csv",
    index=False
)

print(missingness_df.to_string(index=False))


print("\n10. GENERATING CHARTS")

fig, ax = plt.subplots(figsize=(13, 6))

season_plot = season_summary.sort_values("first_date")

ax.bar(
    season_plot["season"].astype(str),
    season_plot["matches"]
)

ax.set_title("IPL Matches Across Seasons")
ax.set_xlabel("Season")
ax.set_ylabel("Number of Matches")
ax.tick_params(axis="x", rotation=45)

fig.tight_layout()
fig.savefig(FIGURES / "matches_by_season.png", dpi=150)
plt.close(fig)


normal_innings = innings[
    innings["super_over"] == False
]

fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(
    normal_innings["runs_from_deliveries"],
    bins=30
)

ax.set_title("Distribution of IPL Innings Scores")
ax.set_xlabel("Total Runs")
ax.set_ylabel("Number of Innings")

fig.tight_layout()
fig.savefig(FIGURES / "innings_score_distribution.png", dpi=150)
plt.close(fig)


fig, ax = plt.subplots(figsize=(11, 6))

top_wickets = dismissal_summary.head(10).sort_values("dismissals")

ax.barh(
    top_wickets["wicket_kind"],
    top_wickets["dismissals"]
)

ax.set_title("IPL Dismissal Types")
ax.set_xlabel("Number of Dismissals")
ax.set_ylabel("Dismissal Type")

fig.tight_layout()
fig.savefig(FIGURES / "dismissal_distribution.png", dpi=150)
plt.close(fig)


fig, ax = plt.subplots(figsize=(11, 7))

top_batters = batting.head(15).sort_values("runs")

ax.barh(
    top_batters["player_name"],
    top_batters["runs"]
)

ax.set_title("Top 15 IPL Run Scorers")
ax.set_xlabel("Total Runs")

fig.tight_layout()
fig.savefig(FIGURES / "top_run_scorers.png", dpi=150)
plt.close(fig)


print("\n11. SAVING EDA REPORT")

summary = {
    "matches": len(matches),
    "innings": len(innings),
    "deliveries": len(deliveries),
    "players": len(players),
    "wickets": len(wickets),
    "total_batter_runs": int(deliveries["batter_runs"].sum()),
    "total_delivery_runs": int(deliveries["total_runs"].sum()),
    "legal_deliveries": int(deliveries["legal_delivery"].sum()),
    "unique_batters": int(deliveries["batter_id"].nunique()),
    "unique_bowlers": int(deliveries["bowler_id"].nunique()),
    "teams": int(team_summary["team"].nunique())
}

(OUT / "eda_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print(json.dumps(summary, indent=2))

report = [
    "# CrickPredict - Exploratory Data Analysis",
    "",
    "## Dataset overview",
    "",
]

for key, value in summary.items():
    report.append(f"- {key}: {value:,}")

report.extend([
    "",
    "## Generated reports",
    ""
])

for file in sorted(OUT.glob("*.csv")):
    report.append(f"- {file.name}")

report.extend([
    "",
    "## Generated visualisations",
    ""
])

for file in sorted(FIGURES.glob("*.png")):
    report.append(f"- {file.name}")

(BASE / "docs/eda_report.md").write_text(
    "\n".join(report) + "\n",
    encoding="utf-8"
)

status_file = BASE / "PROJECT_STATUS.md"
status = status_file.read_text(encoding="utf-8")

if "## Phase 3: Exploratory Data Analysis" not in status:
    status += (
        "\n## Phase 3: Exploratory Data Analysis\n"
        "\n- [ ] Initial EDA generated and verified\n"
        "- [ ] Statistical findings reviewed\n"
    )
    status_file.write_text(status, encoding="utf-8")

print("\nEDA REPORT GENERATED SUCCESSFULLY")
print("Output directory:", OUT)
print("Charts directory:", FIGURES)
print("Documentation:", BASE / "docs/eda_report.md")
