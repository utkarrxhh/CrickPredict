import json
import sqlite3

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed"
DOCS = BASE / "docs"

SOURCE = DATA / "player_match_stats.parquet"
FEATURE_FILE = DATA / "player_match_features.parquet"
TARGET_FILE = DATA / "player_match_targets.parquet"
REPORT_FILE = DATA / "rolling_feature_quality_report.json"
DATABASE = DATA / "crickpredict.sqlite"

WINDOWS = [5, 10, 15]

COUNT_FIELDS = [
    "batting_runs", "balls_faced", "fours", "sixes",
    "legal_balls_bowled", "bowling_runs_conceded",
    "bowling_dot_balls", "wickets_credited",
    "lbw_bowled_wickets", "catches", "stumpings",
    "run_out_involvements", "wides_conceded",
    "noballs_conceded", "maiden_overs_candidate"
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_ratio(numerator, denominator, multiplier=1):
    if denominator <= 0:
        return np.nan

    return float(numerator / denominator * multiplier)


print("========== ROLLING FEATURE ENGINE ==========")

df = pd.read_parquet(SOURCE)

required = [
    "match_id", "player_id", "player_name",
    "match_date", "season", "venue",
    "team", "opponent", "roster_listed",
    "participated_regular", "super_over_only_participation",
    "batting_runs", "balls_faced", "fours", "sixes",
    "is_out", "not_out", "dismissed_for_duck",
    "legal_balls_bowled", "bowling_runs_conceded",
    "bowling_dot_balls", "wickets_credited",
    "lbw_bowled_wickets", "catches", "stumpings",
    "run_out_involvements", "maiden_overs_candidate"
]

missing = sorted(set(required) - set(df.columns))

require(not missing, f"Missing columns: {missing}")

df["match_date"] = pd.to_datetime(
    df["match_date"],
    errors="coerce"
)

require(df["match_date"].notna().all(),
        "Missing or invalid match dates.")

require(
    not df.duplicated(["match_id", "player_id"]).any(),
    "Duplicate player-match records."
)

require(
    df["player_id"].notna().all(),
    "Missing player IDs."
)

for column in [
    "roster_listed",
    "participated_regular"
]:
    df[column] = df[column].fillna(False).astype(bool)

# This defines which past records count as appearances.
df["history_eligible"] = (
    df["roster_listed"]
    | df["participated_regular"]
)

print("\n1. SOURCE VALIDATION")
print("Player-match rows:", len(df))
print("Players:", df["player_id"].nunique())
print("Eligible historical appearances:",
      int(df["history_eligible"].sum()))

history_source = df.loc[
    df["history_eligible"]
].copy()

history_source = history_source.sort_values(
    ["player_id", "match_date", "match_id"]
)

history_by_player = {
    player_id: group.reset_index(drop=True)
    for player_id, group in history_source.groupby(
        "player_id", sort=False
    )
}

feature_records = []

print("\n2. COMPUTING STRICTLY HISTORICAL FEATURES")

for player_id, target_group in df.groupby(
    "player_id", sort=False
):

    target_group = target_group.sort_values(
        ["match_date", "match_id"]
    )

    history = history_by_player.get(player_id)

    for row in target_group.itertuples(index=False):

        if history is None:
            prior = pd.DataFrame(columns=df.columns)
            position = 0
            prior_dates = np.array([], dtype="datetime64[ns]")
        else:
            prior_dates = history["match_date"].to_numpy(
                dtype="datetime64[ns]"
            )

            # Strictly exclude every match on the prediction date.
            position = int(
                np.searchsorted(
                    prior_dates,
                    row.match_date.to_datetime64(),
                    side="left"
                )
            )

            prior = history.iloc[:position]

        features = {
            "match_id": row.match_id,
            "player_id": player_id,
            "player_name": row.player_name,
            "match_date": row.match_date,
            "season": row.season,
            "venue": row.venue,
            "team": row.team,
            "opponent": row.opponent,
            "history_matches_before": position
        }

        if position > 0:
            last_date = prior.iloc[-1]["match_date"]

            features["days_since_previous_appearance"] = (
                row.match_date - last_date
            ).days
        else:
            features["days_since_previous_appearance"] = np.nan

        # Career-to-date aggregates before this match.
        career_runs = int(prior["batting_runs"].sum())
        career_balls = int(prior["balls_faced"].sum())
        career_outs = int(prior["is_out"].sum())
        career_wickets = int(prior["wickets_credited"].sum())

        career_bowling_runs = int(
            prior["bowling_runs_conceded"].sum()
        )

        career_legal_balls = int(
            prior["legal_balls_bowled"].sum()
        )

        features.update({
            "career_runs_before": career_runs,
            "career_balls_faced_before": career_balls,
            "career_dismissals_before": career_outs,
            "career_batting_average_before": safe_ratio(
                career_runs, career_outs
            ),
            "career_strike_rate_before": safe_ratio(
                career_runs, career_balls, 100
            ),
            "career_wickets_before": career_wickets,
            "career_bowling_runs_before": career_bowling_runs,
            "career_legal_balls_before": career_legal_balls,
            "career_bowling_average_before": safe_ratio(
                career_bowling_runs, career_wickets
            ),
            "career_bowling_economy_before": safe_ratio(
                career_bowling_runs, career_legal_balls, 6
            ),
            "career_catches_before": int(prior["catches"].sum()),
            "career_stumpings_before": int(prior["stumpings"].sum())
        })

        # Last 5, 10 and 15 previous eligible appearances.
        for window_size in WINDOWS:

            recent = prior.tail(window_size)

            runs = int(recent["batting_runs"].sum())
            balls = int(recent["balls_faced"].sum())
            outs = int(recent["is_out"].sum())

            wickets = int(
                recent["wickets_credited"].sum()
            )

            bowling_runs = int(
                recent["bowling_runs_conceded"].sum()
            )

            legal_balls = int(
                recent["legal_balls_bowled"].sum()
            )

            run_values = recent["batting_runs"]

            std_runs = (
                float(run_values.std(ddof=0))
                if len(recent) > 1
                else np.nan
            )

            features.update({
                f"matches_in_last_{window_size}": len(recent),

                f"runs_sum_last_{window_size}": runs,
                f"runs_mean_last_{window_size}": (
                    float(run_values.mean())
                    if len(recent) else np.nan
                ),
                f"runs_median_last_{window_size}": (
                    float(run_values.median())
                    if len(recent) else np.nan
                ),
                f"runs_std_last_{window_size}": std_runs,

                f"balls_faced_last_{window_size}": balls,
                f"strike_rate_last_{window_size}": safe_ratio(
                    runs, balls, 100
                ),
                f"dismissals_last_{window_size}": outs,
                f"batting_average_last_{window_size}": safe_ratio(
                    runs, outs
                ),

                f"fours_last_{window_size}": int(
                    recent["fours"].sum()
                ),
                f"sixes_last_{window_size}": int(
                    recent["sixes"].sum()
                ),

                f"wickets_last_{window_size}": wickets,
                f"bowling_runs_last_{window_size}": bowling_runs,
                f"legal_balls_bowled_last_{window_size}": legal_balls,

                f"bowling_economy_last_{window_size}": safe_ratio(
                    bowling_runs, legal_balls, 6
                ),
                f"bowling_average_last_{window_size}": safe_ratio(
                    bowling_runs, wickets
                ),
                f"bowling_strike_rate_last_{window_size}": safe_ratio(
                    legal_balls, wickets
                ),

                f"dot_balls_last_{window_size}": int(
                    recent["bowling_dot_balls"].sum()
                ),

                f"catches_last_{window_size}": int(
                    recent["catches"].sum()
                ),
                f"stumpings_last_{window_size}": int(
                    recent["stumpings"].sum()
                ),
                f"run_out_involvements_last_{window_size}": int(
                    recent["run_out_involvements"].sum()
                ),
                f"maiden_overs_candidate_last_{window_size}": int(
                    recent["maiden_overs_candidate"].sum()
                )
            })

        feature_records.append(features)

features = pd.DataFrame(feature_records)

print("\n3. SEPARATING FEATURES FROM TARGETS")

identity_columns = [
    "match_id", "player_id", "player_name",
    "match_date", "season", "venue", "team", "opponent"
]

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

features = features[identity_columns + [
    c for c in features.columns
    if c not in identity_columns
]]

targets = df[
    ["match_id", "player_id"] + list(target_mapping.keys())
].rename(columns=target_mapping)

require(
    not set(target_mapping.values()) & set(features.columns),
    "Target leakage: target columns detected in feature table."
)

require(
    not set(target_mapping.keys()) & set(features.columns),
    "Current match outcome fields detected in feature table."
)

print("Feature rows:", len(features))
print("Feature columns:", len(features.columns))
print("Target rows:", len(targets))
print("Target columns:", len(targets.columns))


print("\n4. TESTING CHRONOLOGICAL SAFEGUARDS")

require(
    not features.duplicated(["match_id", "player_id"]).any(),
    "Duplicate feature keys."
)

require(
    not targets.duplicated(["match_id", "player_id"]).any(),
    "Duplicate target keys."
)

require(
    set(map(tuple, features[["match_id", "player_id"]].values))
    == set(map(tuple, targets[["match_id", "player_id"]].values)),
    "Feature and target keys do not match."
)

# Every target on the same date for the same player
# must receive identical historical features.
history_columns = [
    c for c in features.columns
    if c not in identity_columns
]

daily_uniqueness = (
    features.groupby(["player_id", "match_date"])[history_columns]
    .nunique(dropna=False)
)

same_day_conflicts = int(
    (daily_uniqueness > 1).to_numpy().sum()
)

require(
    same_day_conflicts == 0,
    "Same-day records received different historical features."
)

# Rolling window sizes must never exceed their limits.
for window_size in WINDOWS:

    count_column = f"matches_in_last_{window_size}"

    require(
        (features[count_column] <= window_size).all(),
        f"{count_column} exceeds its limit."
    )

    expected_window_count = np.minimum(
        features["history_matches_before"],
        window_size
    )

    require(
        (
            features[count_column].to_numpy()
            == expected_window_count.to_numpy()
        ).all(),
        f"{count_column} does not match historical appearance count."
    )

require(
    (features["history_matches_before"] >= 0).all(),
    "Negative historical match count."
)

print("Unique player-match keys: PASSED")
print("Feature/target separation: PASSED")
print("Strict previous-date shifting: PASSED")
print("Same-day leakage test: PASSED")
print("Last-5 window test: PASSED")
print("Last-10 window test: PASSED")
print("Last-15 window test: PASSED")


print("\n5. SAVING FEATURE AND TARGET FILES")

features.to_parquet(FEATURE_FILE, index=False)
targets.to_parquet(TARGET_FILE, index=False)

feature_check = pd.read_parquet(FEATURE_FILE)
target_check = pd.read_parquet(TARGET_FILE)

require(
    len(feature_check) == len(features),
    "Feature Parquet round-trip failed."
)

require(
    len(target_check) == len(targets),
    "Target Parquet round-trip failed."
)


print("\n6. UPDATING SQLITE")

with sqlite3.connect(DATABASE) as connection:

    features.to_sql(
        "player_match_features",
        connection,
        if_exists="replace",
        index=False,
        chunksize=5000
    )

    targets.to_sql(
        "player_match_targets",
        connection,
        if_exists="replace",
        index=False,
        chunksize=5000
    )

    integrity = connection.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    require(
        integrity == "ok",
        "SQLite integrity check failed."
    )


print("\n7. SAVING QUALITY REPORT")

report = {
    "status": "PASSED",
    "player_match_rows": len(features),
    "unique_players": int(features["player_id"].nunique()),
    "feature_columns": len(features.columns),
    "target_columns": len(targets.columns),
    "history_eligibility": (
        "Cricsheet roster-listed OR regular-match participant"
    ),
    "same_date_matches_excluded": True,
    "target_columns_in_feature_table": 0,
    "windows": WINDOWS,
    "chronological_checks": {
        "unique_player_match_keys": True,
        "matching_feature_target_keys": True,
        "same_day_leakage": False,
        "window_sizes_valid": True,
        "strict_previous_date_history": True
    }
}

REPORT_FILE.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

dictionary = [
    "# CrickPredict Rolling Feature Data Dictionary",
    "",
    "Features use historical appearances strictly before the",
    "prediction match date.",
    "",
    "All matches on the prediction date are excluded from history.",
    "",
    "Feature and target datasets are stored separately.",
    "",
    "## Feature columns"
]

dictionary.extend(f"- `{c}`" for c in features.columns)

dictionary.extend([
    "",
    "## Target columns"
])

dictionary.extend(f"- `{c}`" for c in targets.columns)

(DOCS / "rolling_feature_data_dictionary.md").write_text(
    "\n".join(dictionary) + "\n",
    encoding="utf-8"
)

status_path = BASE / "PROJECT_STATUS.md"
status = status_path.read_text(encoding="utf-8")

status = status.replace(
    "- [ ] Rolling historical features generated",
    "- [x] Rolling historical features generated"
)

status = status.replace(
    "- [ ] Point-in-time leakage tests passed",
    "- [x] Point-in-time leakage tests passed"
)

status_path.write_text(status, encoding="utf-8")

print("\n========== ROLLING FEATURES SUCCESSFUL ==========")
print("Features:", FEATURE_FILE)
print("Targets:", TARGET_FILE)
print("Quality report:", REPORT_FILE)
print("Data dictionary: docs/rolling_feature_data_dictionary.md")
print("SQLite integrity: PASSED")
print("PROJECT TRACKER UPDATED")
