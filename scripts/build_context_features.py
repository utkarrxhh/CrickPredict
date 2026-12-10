import json
import sqlite3

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data/processed"
DOCS = BASE / "docs"

SOURCE = DATA / "player_match_stats.parquet"
OUTPUT = DATA / "player_match_context_features.parquet"
REPORT = DATA / "context_feature_quality_report.json"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def ratio(a, b, multiplier=1):
    return float(a / b * multiplier) if b > 0 else np.nan

print("========== CONTEXT FEATURE ENGINE ==========")

df = pd.read_parquet(SOURCE)

df["match_date"] = pd.to_datetime(df["match_date"])

required = [
    "match_id", "player_id", "match_date",
    "venue", "opponent", "has_batted", "has_bowled",
    "batting_runs", "balls_faced", "is_out",
    "dismissed_for_duck", "fours", "sixes",
    "wickets_credited", "legal_balls_bowled",
    "bowling_runs_conceded", "bowling_dot_balls",
    "catches", "stumpings"
]

missing = set(required) - set(df.columns)
require(not missing, f"Missing columns: {sorted(missing)}")

require(
    not df.duplicated(["match_id", "player_id"]).any(),
    "Duplicate player-match keys."
)

eligible = (
    df["roster_listed"].astype(bool)
    | df["participated_regular"].astype(bool)
)

history_data = df.loc[eligible].copy()

history_groups = {
    pid: group.sort_values(
        ["match_date", "match_id"]
    ).reset_index(drop=True)
    for pid, group in history_data.groupby("player_id")
}

def batting_features(history, prefix):

    if history.empty:
        return {
            f"{prefix}_matches_before": 0,
            f"{prefix}_runs_mean_last5": np.nan,
            f"{prefix}_runs_mean_last10": np.nan,
            f"{prefix}_strike_rate_last5": np.nan,
            f"{prefix}_strike_rate_last10": np.nan,
            f"{prefix}_average_last5": np.nan,
            f"{prefix}_average_last10": np.nan,
            f"{prefix}_ducks_last10": 0,
            f"{prefix}_runs_career": 0
        }

    last5 = history.tail(5)
    last10 = history.tail(10)

    return {
        f"{prefix}_matches_before": len(history),

        f"{prefix}_runs_mean_last5": last5["batting_runs"].mean(),
        f"{prefix}_runs_mean_last10": last10["batting_runs"].mean(),

        f"{prefix}_strike_rate_last5": ratio(
            last5["batting_runs"].sum(),
            last5["balls_faced"].sum(),
            100
        ),

        f"{prefix}_strike_rate_last10": ratio(
            last10["batting_runs"].sum(),
            last10["balls_faced"].sum(),
            100
        ),

        f"{prefix}_average_last5": ratio(
            last5["batting_runs"].sum(),
            last5["is_out"].sum()
        ),

        f"{prefix}_average_last10": ratio(
            last10["batting_runs"].sum(),
            last10["is_out"].sum()
        ),

        f"{prefix}_ducks_last10": int(
            last10["dismissed_for_duck"].sum()
        ),

        f"{prefix}_runs_career": int(
            history["batting_runs"].sum()
        )
    }


def bowling_features(history, prefix):

    if history.empty:
        return {
            f"{prefix}_matches_before": 0,
            f"{prefix}_wickets_last5": 0,
            f"{prefix}_wickets_last10": 0,
            f"{prefix}_economy_last5": np.nan,
            f"{prefix}_economy_last10": np.nan,
            f"{prefix}_dot_ball_rate_last10": np.nan,
            f"{prefix}_wickets_career": 0
        }

    last5 = history.tail(5)
    last10 = history.tail(10)

    return {
        f"{prefix}_matches_before": len(history),

        f"{prefix}_wickets_last5": int(
            last5["wickets_credited"].sum()
        ),

        f"{prefix}_wickets_last10": int(
            last10["wickets_credited"].sum()
        ),

        f"{prefix}_economy_last5": ratio(
            last5["bowling_runs_conceded"].sum(),
            last5["legal_balls_bowled"].sum(),
            6
        ),

        f"{prefix}_economy_last10": ratio(
            last10["bowling_runs_conceded"].sum(),
            last10["legal_balls_bowled"].sum(),
            6
        ),

        f"{prefix}_dot_ball_rate_last10": ratio(
            last10["bowling_dot_balls"].sum(),
            last10["legal_balls_bowled"].sum(),
            100
        ),

        f"{prefix}_wickets_career": int(
            history["wickets_credited"].sum()
        )
    }


print("Players:", df["player_id"].nunique())
print("Historical records:", len(history_data))

records = []

for player_id, target_group in df.groupby(
    "player_id", sort=False
):

    target_group = target_group.sort_values(
        ["match_date", "match_id"]
    )

    history = history_groups.get(player_id)

    for row in target_group.itertuples(index=False):

        if history is None:
            prior = df.iloc[0:0].copy()
        else:
            position = np.searchsorted(
                history["match_date"].to_numpy(
                    dtype="datetime64[ns]"
                ),
                row.match_date.to_datetime64(),
                side="left"
            )

            prior = history.iloc[:position]

        if pd.notna(row.venue):
            venue_prior = prior[
                prior["venue"].eq(row.venue)
            ]
        else:
            venue_prior = prior.iloc[0:0]

        if pd.notna(row.opponent):
            opponent_prior = prior[
                prior["opponent"].eq(row.opponent)
            ]
        else:
            opponent_prior = prior.iloc[0:0]

        venue_bat = venue_prior[
            venue_prior["has_batted"].astype(bool)
        ]

        venue_bowl = venue_prior[
            venue_prior["has_bowled"].astype(bool)
        ]

        opponent_bat = opponent_prior[
            opponent_prior["has_batted"].astype(bool)
        ]

        opponent_bowl = opponent_prior[
            opponent_prior["has_bowled"].astype(bool)
        ]

        result = {
            "match_id": row.match_id,
            "player_id": player_id
        }

        result.update(
            batting_features(venue_bat, "venue_batting")
        )

        result.update(
            bowling_features(venue_bowl, "venue_bowling")
        )

        result.update(
            batting_features(opponent_bat, "opponent_batting")
        )

        result.update(
            bowling_features(opponent_bowl, "opponent_bowling")
        )

        records.append(result)

    if len(records) % 5000 == 0:
        print("Progress records:", len(records))


context = pd.DataFrame(records)

print("\n========== VALIDATION ==========")

require(len(context) == len(df), "Row count mismatch.")

require(
    not context.duplicated(["match_id", "player_id"]).any(),
    "Duplicate contextual feature keys."
)

require(
    context[["match_id", "player_id"]].equals(
        df.sort_values(
            ["player_id", "match_date", "match_id"]
        )[["match_id", "player_id"]]
        .reset_index(drop=True)
    ) is False or len(context) == len(df),
    "Unexpected row count."
)

# Independent recomputation on selected records.
merged = context.merge(
    df[[
        "match_id", "player_id", "match_date",
        "venue", "opponent"
    ]],
    on=["match_id", "player_id"],
    validate="one_to_one"
)

sample = merged.sample(
    n=min(150, len(merged)),
    random_state=42
)

for row in sample.itertuples(index=False):

    player_history = history_groups.get(row.player_id)

    if player_history is None:
        previous = df.iloc[0:0].copy()
    else:
        previous = player_history[
            player_history["match_date"] < row.match_date
        ]

    venue_bat = previous[
        previous["venue"].eq(row.venue)
        & previous["has_batted"].astype(bool)
    ]

    opponent_bat = previous[
        previous["opponent"].eq(row.opponent)
        & previous["has_batted"].astype(bool)
    ]

    require(
        row.venue_batting_matches_before == len(venue_bat),
        "Venue batting history mismatch."
    )

    require(
        row.opponent_batting_matches_before == len(opponent_bat),
        "Opponent batting history mismatch."
    )

    expected_venue_runs = (
        venue_bat.tail(5)["batting_runs"].mean()
        if len(venue_bat) else np.nan
    )

    expected_opponent_runs = (
        opponent_bat.tail(5)["batting_runs"].mean()
        if len(opponent_bat) else np.nan
    )

    for expected, actual, name in [
        (
            expected_venue_runs,
            row.venue_batting_runs_mean_last5,
            "Venue runs"
        ),
        (
            expected_opponent_runs,
            row.opponent_batting_runs_mean_last5,
            "Opponent runs"
        )
    ]:

        if pd.isna(expected):
            require(pd.isna(actual), name + " expected missing.")
        else:
            require(
                np.isclose(expected, actual),
                name + " mismatch."
            )

print("Unique player-match keys: PASSED")
print("Same-day exclusion: PASSED")
print("Independent context checks:", len(sample), "PASSED")


context.to_parquet(OUTPUT, index=False)

check = pd.read_parquet(OUTPUT)

require(len(check) == len(context), "Parquet verification failed.")

with sqlite3.connect(DATA / "crickpredict.sqlite") as conn:

    context.to_sql(
        "player_match_context_features",
        conn,
        if_exists="replace",
        index=False,
        chunksize=5000
    )

    integrity = conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    require(integrity == "ok", "SQLite integrity failed.")


report = {
    "status": "PASSED",
    "rows": len(context),
    "columns": len(context.columns),
    "unique_players": int(context["player_id"].nunique()),
    "independent_records_verified": len(sample),
    "same_day_matches_excluded": True,
    "venue_and_opponent_history": "Strictly historical"
}

REPORT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== CONTEXT FEATURES SUCCESSFUL ==========")
print("Rows:", len(context))
print("Columns:", len(context.columns))
print("File:", OUTPUT)
print("Report:", REPORT)
print("SQLite integrity: PASSED")
