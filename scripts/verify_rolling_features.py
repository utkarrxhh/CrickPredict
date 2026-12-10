import numpy as np
import pandas as pd

from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data/processed"

source = pd.read_parquet(
    DATA / "player_match_stats.parquet"
)

features = pd.read_parquet(
    DATA / "player_match_features.parquet"
)

targets = pd.read_parquet(
    DATA / "player_match_targets.parquet"
)

source["match_date"] = pd.to_datetime(source["match_date"])
features["match_date"] = pd.to_datetime(features["match_date"])

print("========== INDEPENDENT ROLLING AUDIT ==========")

assert not features.duplicated(["match_id", "player_id"]).any()
assert not targets.duplicated(["match_id", "player_id"]).any()

print("Unique feature keys: PASSED")

target_mapping = {
    "roster_listed": "target_roster_listed",
    "participated_regular": "target_participated_regular",
    "super_over_only_participation": "target_super_over_only",
    "batting_runs": "target_batting_runs",
    "balls_faced": "target_balls_faced",
    "fours": "target_fours",
    "sixes": "target_sixes",
    "is_out": "target_is_out",
    "not_out": "target_not_out",
    "dismissed_for_duck": "target_duck",
    "wickets_credited": "target_wickets",
    "bowling_runs_conceded": "target_bowling_runs",
    "legal_balls_bowled": "target_legal_balls",
    "bowling_dot_balls": "target_bowling_dot_balls",
    "lbw_bowled_wickets": "target_lbw_bowled_wickets",
    "maiden_overs_candidate": "target_maiden_overs_candidate",
    "catches": "target_catches",
    "stumpings": "target_stumpings",
    "run_out_involvements": "target_run_out_involvements"
}

joined = targets.merge(
    source[
        ["match_id", "player_id"] + list(target_mapping.keys())
    ],
    on=["match_id", "player_id"],
    validate="one_to_one",
    how="outer",
    indicator=True
)

assert (joined["_merge"] == "both").all()

for original, target in target_mapping.items():
    a = joined[target]
    b = joined[original]

    equal = a.eq(b) | (a.isna() & b.isna())

    assert equal.all(), f"Target mismatch: {target}"

print("All 19 target mappings: PASSED")


for forbidden in target_mapping.keys():
    assert forbidden not in features.columns, (
        f"Target leakage detected: {forbidden}"
    )

assert not any(
    column.startswith("target_")
    for column in features.columns
)

print("Feature/target separation: PASSED")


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


def check_value(name, expected, actual):

    if pd.isna(expected):
        assert pd.isna(actual), (
            f"{name}: expected NaN, received {actual}"
        )
    else:
        assert np.isclose(
            float(expected),
            float(actual),
            rtol=1e-9,
            atol=1e-8
        ), (
            f"{name}: expected {expected}, received {actual}"
        )


def safe_ratio(a, b, multiplier=1):
    return a / b * multiplier if b > 0 else np.nan


rng = np.random.default_rng(42)

sample_indices = set(
    features.sample(
        n=min(120, len(features)),
        random_state=42
    ).index
)

for threshold in [0, 1, 5, 10, 15]:
    candidates = features.index[
        features["history_matches_before"] >= threshold
        if threshold > 0
        else features["history_matches_before"] == 0
    ]

    if len(candidates):
        selected = rng.choice(
            candidates,
            size=min(10, len(candidates)),
            replace=False
        )
        sample_indices.update(selected)


sample = features.loc[list(sample_indices)]

print("\nIndependent records selected:", len(sample))

tested = 0

for _, row in sample.iterrows():

    pid = row["player_id"]

    history = history_groups.get(pid)

    if history is None:
        prior = source.iloc[0:0].copy()
    else:
        prior = history[
            history["match_date"] < row["match_date"]
        ].copy()

    prior = prior.sort_values(
        ["match_date", "match_id"]
    )

    check_value(
        "history_matches_before",
        len(prior),
        row["history_matches_before"]
    )

    if len(prior):
        expected_days = (
            row["match_date"] - prior.iloc[-1]["match_date"]
        ).days
    else:
        expected_days = np.nan

    check_value(
        "days_since_previous_appearance",
        expected_days,
        row["days_since_previous_appearance"]
    )

    runs = int(prior["batting_runs"].sum())
    balls = int(prior["balls_faced"].sum())
    outs = int(prior["is_out"].sum())
    wickets = int(prior["wickets_credited"].sum())

    bowling_runs = int(
        prior["bowling_runs_conceded"].sum()
    )
    legal_balls = int(
        prior["legal_balls_bowled"].sum()
    )

    career_checks = {
        "career_runs_before": runs,
        "career_balls_faced_before": balls,
        "career_dismissals_before": outs,
        "career_batting_average_before": safe_ratio(runs, outs),
        "career_strike_rate_before": safe_ratio(runs, balls, 100),
        "career_wickets_before": wickets,
        "career_bowling_runs_before": bowling_runs,
        "career_legal_balls_before": legal_balls,
        "career_bowling_average_before": safe_ratio(bowling_runs, wickets),
        "career_bowling_economy_before": safe_ratio(bowling_runs, legal_balls, 6),
        "career_catches_before": int(prior["catches"].sum()),
        "career_stumpings_before": int(prior["stumpings"].sum())
    }

    for name, expected in career_checks.items():
        check_value(name, expected, row[name])

    for window in [5, 10, 15]:

        recent = prior.tail(window)

        runs = int(recent["batting_runs"].sum())
        balls = int(recent["balls_faced"].sum())
        outs = int(recent["is_out"].sum())
        wickets = int(recent["wickets_credited"].sum())

        bowling_runs = int(
            recent["bowling_runs_conceded"].sum()
        )
        legal_balls = int(
            recent["legal_balls_bowled"].sum()
        )

        rv = recent["batting_runs"]

        expected_features = {
            f"matches_in_last_{window}": len(recent),
            f"runs_sum_last_{window}": runs,
            f"runs_mean_last_{window}": (
                rv.mean() if len(recent) else np.nan
            ),
            f"runs_median_last_{window}": (
                rv.median() if len(recent) else np.nan
            ),
            f"runs_std_last_{window}": (
                rv.std(ddof=0) if len(recent) > 1 else np.nan
            ),
            f"strike_rate_last_{window}": safe_ratio(runs, balls, 100),
            f"batting_average_last_{window}": safe_ratio(runs, outs),
            f"wickets_last_{window}": wickets,
            f"bowling_economy_last_{window}": safe_ratio(
                bowling_runs, legal_balls, 6
            ),
            f"bowling_average_last_{window}": safe_ratio(
                bowling_runs, wickets
            ),
            f"bowling_strike_rate_last_{window}": safe_ratio(
                legal_balls, wickets
            )
        }

        for name, expected in expected_features.items():
            check_value(name, expected, row[name])

    tested += 1


print("Manual chronological recomputations: PASSED")
print("Independent records verified:", tested)

print("\nALL INDEPENDENT ROLLING CHECKS PASSED")
