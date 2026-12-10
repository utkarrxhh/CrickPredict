import json
import sqlite3

from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed"
DOCS = BASE / "docs"

OUTPUT = DATA / "player_match_stats.parquet"
DATABASE = DATA / "crickpredict.sqlite"
REPORT = DATA / "player_match_quality_report.json"

print("========== PLAYER-MATCH FEATURE ENGINEERING ==========")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_data(filename):
    path = DATA / filename
    require(path.exists(), f"Missing dataset: {path}")
    return pd.read_parquet(path)


matches = read_data("matches.parquet")
innings = read_data("innings.parquet")
deliveries = read_data("deliveries.parquet")
wickets = read_data("wickets.parquet")
roster = read_data("match_roster.parquet")
players = read_data("players.parquet")


print("\n1. PREPARING SOURCE DATA")

innings_context = innings[
    ["match_id", "innings_number", "super_over"]
]

d = deliveries.merge(
    innings_context,
    on=["match_id", "innings_number"],
    how="left",
    validate="many_to_one"
)

require(d["super_over"].notna().all(),
        "Some deliveries have no matching innings.")

d["super_over"] = d["super_over"].astype(bool)

regular = d.loc[~d["super_over"]].copy()

super_over_deliveries = d.loc[d["super_over"]].copy()

print("All deliveries:", len(d))
print("Regular T20 deliveries:", len(regular))
print("Super Over deliveries:", len(super_over_deliveries))


print("\n2. IDENTIFYING MATCH PARTICIPANTS")

event_frames = []


def add_participant_events(data, id_column, team_column, source):
    frame = data[
        ["match_id", id_column, team_column, "super_over"]
    ].copy()

    frame = frame.rename(columns={
        id_column: "player_id",
        team_column: "team"
    })

    frame["source"] = source

    frame = frame.dropna(subset=["player_id", "team"])

    event_frames.append(frame)


add_participant_events(
    d, "batter_id", "batting_team", "striker"
)

add_participant_events(
    d, "non_striker_id", "batting_team", "non_striker"
)

add_participant_events(
    d, "bowler_id", "bowling_team", "bowler"
)


wctx = wickets.merge(
    d[
        [
            "match_id", "innings_number",
            "delivery_sequence", "super_over",
            "batting_team", "bowling_team", "bowler_id"
        ]
    ],
    on=[
        "match_id", "innings_number",
        "delivery_sequence"
    ],
    how="left",
    validate="many_to_one"
)

require(wctx["super_over"].notna().all(),
        "Some wickets have no matching delivery.")


dismissed_events = wctx[
    [
        "match_id", "player_out_id",
        "batting_team", "super_over"
    ]
].rename(columns={
    "player_out_id": "player_id",
    "batting_team": "team"
})

dismissed_events["source"] = "dismissed"

event_frames.append(dismissed_events.dropna(
    subset=["player_id", "team"]
))


fielder_records = []
fielder_events = []

for row in wctx.itertuples(index=False):

    ids = json.loads(row.fielder_ids_json or "[]")
    names = json.loads(row.fielder_names_json or "[]")

    require(len(ids) == len(names),
            "Fielder ID/name arrays do not match.")

    participants = {}

    for player_id, name in zip(ids, names):
        if player_id is not None:
            participants[player_id] = name

    if row.wicket_kind == "caught and bowled":
        require(row.bowler_id is not None,
                "Missing bowler ID.")
        participants.setdefault(row.bowler_id, None)

    stumping_id = (
        next(iter(participants))
        if row.wicket_kind == "stumped"
        and len(participants) == 1
        else None
    )

    for player_id in participants:

        fielder_events.append({
            "match_id": row.match_id,
            "player_id": player_id,
            "team": row.bowling_team,
            "super_over": bool(row.super_over),
            "source": "fielder"
        })

        if bool(row.super_over):
            continue

        fielder_records.append({
            "match_id": row.match_id,
            "player_id": player_id,
            "catches": int(
                row.wicket_kind in ["caught", "caught and bowled"]
                and (
                    row.wicket_kind == "caught"
                    or player_id == row.bowler_id
                )
            ),
            "stumpings": int(player_id == stumping_id),
            "run_out_involvements": int(
                row.wicket_kind == "run out"
            )
        })



if fielder_events:
    event_frames.append(pd.DataFrame(fielder_events))


events = pd.concat(event_frames, ignore_index=True)

events["super_over"] = events["super_over"].astype(bool)

event_summary = (
    events.groupby(["match_id", "player_id"])
    .agg(
        event_team=("team", "first"),
        event_team_variants=("team", "nunique"),
        event_count=("source", "size"),
        participated_regular=(
            "super_over", lambda x: (~x).any()
        ),
        participated_super_over=("super_over", "any")
    )
    .reset_index()
)

regular_events = events.loc[~events["super_over"]].copy()

regular_role_summary = (
    regular_events.groupby(["match_id", "player_id"])
    .agg(
        was_striker=(
            "source", lambda x: (x == "striker").any()
        ),
        was_non_striker=(
            "source", lambda x: (x == "non_striker").any()
        ),
        was_bowler=(
            "source", lambda x: (x == "bowler").any()
        ),
        was_dismissed=(
            "source", lambda x: (x == "dismissed").any()
        ),
        was_fielder=(
            "source", lambda x: (x == "fielder").any()
        )
    )
    .reset_index()
)

event_summary = event_summary.merge(
    regular_role_summary,
    on=["match_id", "player_id"],
    how="left",
    validate="one_to_one"
)


require(
    (event_summary["event_team_variants"] == 1).all(),
    "A player appears for multiple teams in the same match."
)


print("\n3. BUILDING PLAYER-MATCH BASE TABLE")

roster_base = roster[
    ["match_id", "player_id", "team"]
].copy()

require(
    not roster_base.duplicated(["match_id", "player_id"]).any(),
    "Duplicate roster player-match entries."
)

roster_base = roster_base.rename(columns={
    "team": "roster_team"
})

base = roster_base.merge(
    event_summary,
    on=["match_id", "player_id"],
    how="outer",
    validate="one_to_one"
)

team_conflicts = base[
    base["roster_team"].notna()
    & base["event_team"].notna()
    & (base["roster_team"] != base["event_team"])
]

require(
    team_conflicts.empty,
    "Roster and delivery team assignments disagree."
)

base["team"] = (
    base["roster_team"]
    .combine_first(base["event_team"])
)

base["roster_listed"] = base["roster_team"].notna()
base["recorded_delivery_participant"] = (
    base["event_count"].notna()
)

base = base.merge(
    players[["player_id", "canonical_name"]],
    on="player_id",
    how="left",
    validate="many_to_one"
)

require(
    base["canonical_name"].notna().all(),
    "Some player IDs do not exist in the player registry."
)

base = base.rename(columns={
    "canonical_name": "player_name"
})


aliases = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Kings XI Punjab": "Punjab Kings",
    "Delhi Daredevils": "Delhi Capitals",
    "Rising Pune Supergiants": "Rising Pune Supergiant"
}

match_context = matches[
    [
        "match_id", "season", "match_date", "venue",
        "team_1", "team_2", "toss_winner",
        "toss_decision"
    ]
].copy()

for column in ["team_1", "team_2", "toss_winner"]:
    match_context[column] = match_context[column].replace(aliases)

base["team"] = base["team"].replace(aliases)

base = base.merge(
    match_context,
    on="match_id",
    how="left",
    validate="many_to_one"
)

require(
    base["team"].notna().all(),
    "Some player-match records have no team."
)

valid_team = (
    (base["team"] == base["team_1"])
    | (base["team"] == base["team_2"])
)

require(
    valid_team.all(),
    "A player is assigned to a team outside the match."
)

base["opponent"] = np.where(
    base["team"] == base["team_1"],
    base["team_2"],
    base["team_1"]
)

for column in [
    "participated_regular",
    "participated_super_over",
    "was_striker",
    "was_non_striker",
    "was_bowler",
    "was_dismissed",
    "was_fielder"
]:
    base[column] = base[column].fillna(False).astype(bool)

base["roster_listed"] = base["roster_listed"].astype(bool)
base["recorded_delivery_participant"] = (
    base["recorded_delivery_participant"].fillna(False).astype(bool)
)

print("Player-match base rows:", len(base))
print("Unique players:", base["player_id"].nunique())
print("Matches represented:", base["match_id"].nunique())


print("\n4. CALCULATING BATTING STATISTICS")

batting_source = regular.copy()

batting_source["balls_faced_event"] = (
    batting_source["wides"] == 0
).astype(int)

batting_stats = (
    batting_source.groupby(["match_id", "batter_id"])
    .agg(
        batting_runs=("batter_runs", "sum"),
        balls_faced=("balls_faced_event", "sum"),
        fours=("is_four_boundary", "sum"),
        sixes=("is_six_boundary", "sum"),
        batting_innings=("innings_number", "nunique")
    )
    .reset_index()
    .rename(columns={"batter_id": "player_id"})
)

print("Batting records:", len(batting_stats))


print("\n5. CALCULATING BOWLING STATISTICS")

bowling_source = regular.copy()

bowling_source["bowling_runs_event"] = (
    bowling_source["batter_runs"]
    + bowling_source["wides"]
    + bowling_source["noballs"]
)

bowling_source["dot_ball_event"] = (
    bowling_source["legal_delivery"].astype(bool)
    & (bowling_source["batter_runs"] == 0)
    & (
        (bowling_source["total_runs"] == 0)
        | (bowling_source["byes"] > 0)
        | (bowling_source["legbyes"] > 0)
    )
).astype(int)

bowling_stats = (
    bowling_source.groupby(["match_id", "bowler_id"])
    .agg(
        legal_balls_bowled=("legal_delivery", "sum"),
        bowling_runs_conceded=("bowling_runs_event", "sum"),
        bowling_dot_balls=("dot_ball_event", "sum"),
        wides_conceded=("wides", "sum"),
        noballs_conceded=("noballs", "sum"),
        innings_bowled=("innings_number", "nunique")
    )
    .reset_index()
    .rename(columns={"bowler_id": "player_id"})
)


print("\n6. CALCULATING CREDited WICKETS")

regular_wickets = wctx.loc[
    ~wctx["super_over"]
].copy()

credited_kinds = {
    "bowled",
    "caught",
    "caught and bowled",
    "lbw",
    "stumped",
    "hit wicket"
}

credited = regular_wickets[
    regular_wickets["wicket_kind"].isin(credited_kinds)
]

bowling_wickets = (
    credited.groupby(["match_id", "bowler_id"])
    .agg(
        wickets_credited=("wicket_kind", "size"),
        lbw_bowled_wickets=(
            "wicket_kind",
            lambda x: x.isin(["lbw", "bowled"]).sum()
        )
    )
    .reset_index()
    .rename(columns={"bowler_id": "player_id"})
)

dismissal_stats = (
    regular_wickets.groupby(["match_id", "player_out_id"])
    .agg(
        dismissal_events=("wicket_kind", "size"),
        is_out=(
            "wicket_kind",
            lambda x: x.ne("retired hurt").any()
        ),
        dismissal_kinds_json=(
            "wicket_kind",
            lambda x: json.dumps(list(x))
        )
    )
    .reset_index()
    .rename(columns={"player_out_id": "player_id"})
)


print("\n7. CALCULATING FIELDING STATISTICS")

if fielder_records:
    fielding_source = pd.DataFrame(fielder_records)

    fielding_stats = (
        fielding_source.groupby(["match_id", "player_id"])
        .agg(
            catches=("catches", "sum"),
            stumpings=("stumpings", "sum"),
            run_out_involvements=("run_out_involvements", "sum")
        )
        .reset_index()
    )
else:
    fielding_stats = pd.DataFrame(columns=[
        "match_id", "player_id",
        "catches", "stumpings", "run_out_involvements"
    ])


print("\n8. IDENTIFYING CANDIDATE MAIDEN OVERS")

over_summary = (
    bowling_source.groupby([
        "match_id", "innings_number",
        "over_number", "bowler_id"
    ])
    .agg(
        legal_balls=("legal_delivery", "sum"),
        bowler_runs=("bowling_runs_event", "sum"),
        team_runs=("total_runs", "sum")
    )
    .reset_index()
)

over_summary["maiden_candidate"] = (
    (over_summary["legal_balls"] == 6)
    & (over_summary["bowler_runs"] == 0)
)

maidens = (
    over_summary.groupby(["match_id", "bowler_id"])
    .agg(
        maiden_overs_candidate=("maiden_candidate", "sum")
    )
    .reset_index()
    .rename(columns={"bowler_id": "player_id"})
)


print("\n9. MERGING PLAYER PERFORMANCE STATISTICS")

stats = [
    batting_stats,
    bowling_stats,
    bowling_wickets,
    dismissal_stats,
    fielding_stats,
    maidens
]

for frame in stats:
    base = base.merge(
        frame,
        on=["match_id", "player_id"],
        how="left",
        validate="one_to_one"
    )

count_columns = [
    "batting_runs", "balls_faced", "fours", "sixes",
    "batting_innings",
    "legal_balls_bowled", "bowling_runs_conceded",
    "bowling_dot_balls", "wides_conceded",
    "noballs_conceded", "innings_bowled",
    "wickets_credited", "lbw_bowled_wickets",
    "dismissal_events", "catches", "stumpings",
    "run_out_involvements", "maiden_overs_candidate"
]

for column in count_columns:
    if column not in base:
        base[column] = 0

    base[column] = base[column].fillna(0).astype("int64")

base["is_out"] = base["is_out"].fillna(False).astype(bool)

base["has_batted"] = (
    base["was_striker"]
    | base["was_non_striker"]
    | base["is_out"]
)

base["has_bowled"] = base["was_bowler"].astype(bool)

base["not_out"] = base["has_batted"] & ~base["is_out"]

base["dismissed_for_duck"] = (
    base["is_out"] & (base["batting_runs"] == 0)
)

base["super_over_only_participation"] = (
    base["participated_super_over"]
    & ~base["participated_regular"]
)

base["batting_strike_rate"] = np.where(
    base["balls_faced"] > 0,
    base["batting_runs"] / base["balls_faced"] * 100,
    np.nan
)

base["bowling_economy"] = np.where(
    base["legal_balls_bowled"] > 0,
    base["bowling_runs_conceded"]
    / (base["legal_balls_bowled"] / 6),
    np.nan
)

base["bowling_average"] = np.where(
    base["wickets_credited"] > 0,
    base["bowling_runs_conceded"]
    / base["wickets_credited"],
    np.nan
)

base["bowling_strike_rate"] = np.where(
    base["wickets_credited"] > 0,
    base["legal_balls_bowled"]
    / base["wickets_credited"],
    np.nan
)


print("\n10. VALIDATING PERFORMANCE TOTALS")

require(
    not base.duplicated(["match_id", "player_id"]).any(),
    "Duplicate player-match rows found."
)

require(
    base["player_id"].notna().all(),
    "Missing player IDs found."
)

expected_batting_runs = int(regular["batter_runs"].sum())
observed_batting_runs = int(base["batting_runs"].sum())

require(
    expected_batting_runs == observed_batting_runs,
    "Player batting runs do not reconcile."
)

expected_balls = int((regular["wides"] == 0).sum())
observed_balls = int(base["balls_faced"].sum())

require(
    expected_balls == observed_balls,
    "Balls-faced totals do not reconcile."
)

expected_legal_balls = int(regular["legal_delivery"].sum())
observed_legal_balls = int(base["legal_balls_bowled"].sum())

require(
    expected_legal_balls == observed_legal_balls,
    "Bowling legal-ball totals do not reconcile."
)

expected_bowling_runs = int(
    (
        regular["batter_runs"]
        + regular["wides"]
        + regular["noballs"]
    ).sum()
)

observed_bowling_runs = int(base["bowling_runs_conceded"].sum())

require(
    expected_bowling_runs == observed_bowling_runs,
    "Bowling runs conceded do not reconcile."
)

expected_wickets = int(len(credited))
observed_wickets = int(base["wickets_credited"].sum())

require(
    expected_wickets == observed_wickets,
    "Credited wicket totals do not reconcile."
)

print("Unique player-match keys: PASSED")
print("Batting runs reconciliation: PASSED")
print("Balls faced reconciliation: PASSED")
print("Bowling legal balls reconciliation: PASSED")
print("Bowling runs reconciliation: PASSED")
print("Credited wickets reconciliation: PASSED")


print("\n11. SAVING PLAYER-MATCH DATASET")

column_order = [
    "match_id", "match_date", "season", "venue",
    "player_id", "player_name", "team", "opponent",
    "toss_winner", "toss_decision",
    "roster_listed", "recorded_delivery_participant",
    "participated_regular", "participated_super_over",
    "super_over_only_participation",
    "was_striker", "was_non_striker", "was_bowler",
    "was_fielder", "was_dismissed", "has_batted", "has_bowled",
    "batting_runs", "balls_faced", "fours", "sixes",
    "batting_innings", "batting_strike_rate",
    "is_out", "not_out", "dismissed_for_duck",
    "dismissal_events", "dismissal_kinds_json",
    "legal_balls_bowled", "bowling_runs_conceded",
    "bowling_dot_balls", "wides_conceded",
    "noballs_conceded", "innings_bowled",
    "wickets_credited", "lbw_bowled_wickets",
    "bowling_economy", "bowling_average",
    "bowling_strike_rate", "maiden_overs_candidate",
    "catches", "stumpings", "run_out_involvements"
]

output = base[column_order].copy()

require(
    output["match_id"].nunique() == len(matches),
    "Some matches are missing from the player-match dataset."
)

require(
    len(output) >= len(roster),
    "Player-match dataset unexpectedly lost roster records."
)

output = output.sort_values(
    ["match_date", "match_id", "team", "player_name"]
).reset_index(drop=True)

output.to_parquet(OUTPUT, index=False)

reloaded = pd.read_parquet(OUTPUT)

require(
    len(reloaded) == len(output),
    "Parquet round-trip failed."
)

require(
    not reloaded.duplicated(["match_id", "player_id"]).any(),
    "Duplicate keys after Parquet reload."
)


print("\n12. UPDATING SQLITE DATABASE")

with sqlite3.connect(DATABASE) as connection:

    output.to_sql(
        "player_match_stats",
        connection,
        if_exists="replace",
        index=False,
        chunksize=5000
    )

    database_rows = connection.execute(
        "SELECT COUNT(*) FROM player_match_stats"
    ).fetchone()[0]

    require(
        database_rows == len(output),
        "SQLite row count mismatch."
    )

    integrity = connection.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    require(integrity == "ok", "SQLite integrity check failed.")


report = {
    "status": "PASSED",
    "matches": int(output["match_id"].nunique()),
    "players": int(output["player_id"].nunique()),
    "player_match_rows": int(len(output)),
    "regular_deliveries": int(len(regular)),
    "super_over_deliveries_excluded": int(len(super_over_deliveries)),
    "batting_runs_reconciled": observed_batting_runs,
    "balls_faced_reconciled": observed_balls,
    "bowling_balls_reconciled": observed_legal_balls,
    "bowling_runs_reconciled": observed_bowling_runs,
    "credited_wickets_reconciled": observed_wickets,
    "duplicate_player_match_keys": 0,
    "run_out_direct_hit_status": "NOT AVAILABLE",
    "role_metadata": "NOT INFERRED",
    "confirmed_playing_xi": "NOT INFERRED",
    "super_over_performance_included": False
}

REPORT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)


dictionary = [
    "# Player-Match Statistics Data Dictionary",
    "",
    "One row per player per match.",
    "",
    "Regular T20 innings are included; Super Over performance is excluded.",
    "",
    "Run-out direct-hit status is not inferred.",
    "Cricsheet roster membership is not treated as confirmed playing XI.",
    ""
]

for column in output.columns:
    dictionary.append(f"- `{column}`")

(DOCS / "player_match_stats_data_dictionary.md").write_text(
    "\n".join(dictionary) + "\n",
    encoding="utf-8"
)


status_path = BASE / "PROJECT_STATUS.md"
status = status_path.read_text(encoding="utf-8")

status = status.replace(
    "- [ ] Player-match performance dataset generated",
    "- [x] Player-match performance dataset generated"
)

status_path.write_text(status, encoding="utf-8")

print("\n========== FINAL PLAYER-MATCH RESULTS ==========")
print("Matches:", report["matches"])
print("Unique players:", report["players"])
print("Player-match rows:", report["player_match_rows"])
print("Regular deliveries:", report["regular_deliveries"])
print("Super Over deliveries excluded:",
      report["super_over_deliveries_excluded"])
print("Credited wickets:", report["credited_wickets_reconciled"])

print("\nParquet:", OUTPUT)
print("SQLite:", DATABASE)
print("Quality report:", REPORT)
print("Data dictionary:",
      DOCS / "player_match_stats_data_dictionary.md")

print("\nPLAYER-MATCH FEATURE GENERATION SUCCESSFUL")
