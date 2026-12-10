import numpy as np
import pandas as pd
from pathlib import Path
import json

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data/processed"

source = pd.read_parquet(
    DATA / "player_match_stats.parquet"
)

context = pd.read_parquet(
    DATA / "player_match_context_features.parquet"
)

source["match_date"] = pd.to_datetime(source["match_date"])

print("========== INDEPENDENT CONTEXT AUDIT ==========")

keys = ["match_id", "player_id"]

assert not source.duplicated(keys).any()
assert not context.duplicated(keys).any()
assert len(source) == len(context)

key_check = source[keys].merge(
    context[keys],
    on=keys,
    how="outer",
    indicator=True,
    validate="one_to_one"
)

assert (key_check["_merge"] == "both").all()

print("Unique player-match keys: PASSED")
print("Complete source/context key matching: PASSED")

source["history_eligible"] = (
    source["roster_listed"].astype(bool)
    | source["participated_regular"].astype(bool)
)

history_groups = {
    pid: group.sort_values(
        ["match_date", "match_id"]
    ).reset_index(drop=True)
    for pid, group in source[
        source["history_eligible"]
    ].groupby("player_id")
}


def ratio(a, b, multiplier=1):
    return a / b * multiplier if b > 0 else np.nan


def close(column, expected, actual):

    if pd.isna(expected):
        assert pd.isna(actual), (
            f"{column}: expected NaN, found {actual}"
        )
    else:
        assert np.isclose(
            float(expected),
            float(actual),
            rtol=1e-9,
            atol=1e-8
        ), (
            f"{column}: expected {expected}, found {actual}"
        )


def expected_batting(history, prefix):

    last5 = history.tail(5)
    last10 = history.tail(10)

    return {
        f"{prefix}_matches_before": len(history),

        f"{prefix}_runs_mean_last5": (
            last5["batting_runs"].mean()
            if len(last5) else np.nan
        ),

        f"{prefix}_runs_mean_last10": (
            last10["batting_runs"].mean()
            if len(last10) else np.nan
        ),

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


def expected_bowling(history, prefix):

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


sample_data = context.merge(
    source[
        keys + ["match_date", "venue", "opponent"]
    ],
    on=keys,
    how="inner",
    validate="one_to_one"
)

sample = sample_data.sample(
    n=min(250, len(sample_data)),
    random_state=42
)

print("\nIndependent sample size:", len(sample))

verified_features = set()
verified_records = 0

for _, row in sample.iterrows():

    history = history_groups.get(row["player_id"])

    if history is None:
        prior = source.iloc[0:0].copy()
    else:
        prior = history[
            history["match_date"] < row["match_date"]
        ]

    assert (
        prior.empty
        or prior["match_date"].max() < row["match_date"]
    )

    if pd.notna(row["venue"]):
        venue = prior[
            prior["venue"].eq(row["venue"])
        ]
    else:
        venue = prior.iloc[0:0]

    if pd.notna(row["opponent"]):
        opponent = prior[
            prior["opponent"].eq(row["opponent"])
        ]
    else:
        opponent = prior.iloc[0:0]

    groups = {
        "venue_batting": venue[
            venue["has_batted"].astype(bool)
        ],
        "venue_bowling": venue[
            venue["has_bowled"].astype(bool)
        ],
        "opponent_batting": opponent[
            opponent["has_batted"].astype(bool)
        ],
        "opponent_bowling": opponent[
            opponent["has_bowled"].astype(bool)
        ]
    }

    expected = {}

    expected.update(
        expected_batting(
            groups["venue_batting"], "venue_batting"
        )
    )

    expected.update(
        expected_bowling(
            groups["venue_bowling"], "venue_bowling"
        )
    )

    expected.update(
        expected_batting(
            groups["opponent_batting"], "opponent_batting"
        )
    )

    expected.update(
        expected_bowling(
            groups["opponent_bowling"], "opponent_bowling"
        )
    )

    for column, value in expected.items():
        close(column, value, row[column])
        verified_features.add(column)

    verified_records += 1


assert len(verified_features) == 32

print("Venue batting: PASSED")
print("Venue bowling: PASSED")
print("Opponent batting: PASSED")
print("Opponent bowling: PASSED")
print("All contextual columns verified:", len(verified_features))
print("Independent records verified:", verified_records)
print("Strict historical dates: PASSED")


report = {
    "status": "PASSED",
    "records": len(context),
    "unique_players": int(context["player_id"].nunique()),
    "context_columns": len(context.columns),
    "independently_verified_records": verified_records,
    "independently_verified_context_features": len(verified_features),
    "same_day_matches_excluded": True,
    "source_key_matching": True
}

(DATA / "context_feature_independent_audit.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== CONTEXT AUDIT SUCCESSFUL ==========")
print(json.dumps(report, indent=2))
