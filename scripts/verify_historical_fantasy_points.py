from pathlib import Path
import json
import sqlite3

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "processed"

STATS_PATH = BASE / "player_match_stats.parquet"
ELIGIBILITY_PATH = BASE / "player_match_eligibility.parquet"
WICKETS_PATH = BASE / "wickets.parquet"
INNINGS_PATH = BASE / "innings.parquet"
OUTPUT_PATH = BASE / "player_match_fantasy_points.parquet"
RUNOUT_PATH = BASE / "runout_attribution_audit.parquet"
REPORT_PATH = BASE / "fantasy_points_quality_report.json"
DATABASE = BASE / "crickpredict.sqlite"

KEYS = ["match_id", "player_id"]

print("\n========== INDEPENDENT FANTASY POINTS AUDIT ==========")

for path in [
    STATS_PATH,
    ELIGIBILITY_PATH,
    WICKETS_PATH,
    INNINGS_PATH,
    OUTPUT_PATH,
    RUNOUT_PATH,
    REPORT_PATH,
    DATABASE,
]:
    if not path.exists():
        raise SystemExit(f"Required file missing: {path}")

stats = pd.read_parquet(STATS_PATH)
eligibility = pd.read_parquet(ELIGIBILITY_PATH)
wickets = pd.read_parquet(WICKETS_PATH)
innings = pd.read_parquet(INNINGS_PATH)
result = pd.read_parquet(OUTPUT_PATH)
runout_audit = pd.read_parquet(RUNOUT_PATH)

report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

# --------------------------------------------------
# 1. NORMALISE AND MATCH SOURCE KEYS
# --------------------------------------------------

print("\n1. SOURCE KEY RECONCILIATION")

for name, frame in [
    ("statistics", stats),
    ("eligibility", eligibility),
    ("output", result),
]:
    frame["match_id"] = pd.to_numeric(
        frame["match_id"], errors="raise"
    ).astype("int64")

    frame["player_id"] = (
        frame["player_id"].astype("string").str.strip()
    )

    if frame[KEYS].isna().any().any():
        raise SystemExit(f"Null key found in {name}")

    if frame.duplicated(KEYS).any():
        raise SystemExit(f"Duplicate key found in {name}")

def key_set(frame):
    return set(
        map(
            tuple,
            frame[KEYS].itertuples(index=False, name=None)
        )
    )

assert key_set(stats) == key_set(eligibility)
assert key_set(stats) == key_set(result)

source = stats.merge(
    eligibility[
        KEYS + [
            "reconstructed_starting_xi",
            "playing_substitute_bonus_candidate",
            "fantasy_eligible_candidate",
            "non_roster_participant",
        ]
    ],
    on=KEYS,
    how="inner",
    validate="one_to_one",
)

if len(source) != 28106:
    raise SystemExit(f"Unexpected source record count: {len(source)}")


# Align independently loaded source records to the exact output key order.
# Matching key sets alone does not guarantee identical row ordering.
source = result[KEYS].merge(
    source,
    on=KEYS,
    how="left",
    validate="one_to_one",
    sort=False,
)

if len(source) != len(result):
    raise SystemExit("Source/output alignment row count mismatch.")

if not source[KEYS].equals(result[KEYS]):
    raise SystemExit("Source/output row ordering mismatch.")

print("Source/output row alignment: PASSED")

if int(source["fantasy_eligible_candidate"].sum()) != 27909:
    raise SystemExit("Fantasy eligibility count mismatch.")

print("Statistics/eligibility keys: PASSED")
print("Statistics/output keys: PASSED")
print("Source records:", len(source))
print("Fantasy-eligible records:",
      int(source["fantasy_eligible_candidate"].sum()))

# --------------------------------------------------
# 2. REBUILD RUN-OUT BOUNDS FROM RAW WICKET RECORDS
# --------------------------------------------------

print("\n2. INDEPENDENT RUN-OUT RECONSTRUCTION")

wickets["match_id"] = pd.to_numeric(
    wickets["match_id"], errors="raise"
).astype("int64")

innings["match_id"] = pd.to_numeric(
    innings["match_id"], errors="raise"
).astype("int64")

wicket_data = wickets.merge(
    innings[["match_id", "innings_number", "super_over"]],
    on=["match_id", "innings_number"],
    how="left",
    validate="many_to_one",
)

if wicket_data["super_over"].isna().any():
    raise SystemExit("Unmatched wicket innings.")

runouts = wicket_data[
    wicket_data["wicket_kind"].eq("run out")
    & ~wicket_data["super_over"].astype(bool)
].copy()

def parse_fielder_ids(value):
    if value is None or pd.isna(value):
        return []
    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise ValueError("Fielder IDs must be a JSON list.")
    return [str(x) for x in parsed]

valid_keys = key_set(stats)

expected_runout_bounds = {}
expected_events = {}
fielder_distribution = {}
named_involvements = 0

for row in runouts.itertuples(index=False):
    ids = parse_fielder_ids(row.fielder_ids_json)

    if len(ids) != len(set(ids)):
        raise SystemExit("Duplicate fielder ID in run-out record.")

    if len(ids) > 3:
        raise SystemExit("Unexpected run-out fielder count.")

    count = len(ids)
    fielder_distribution[count] = (
        fielder_distribution.get(count, 0) + 1
    )
    named_involvements += count

    event_key = (
        int(row.match_id),
        int(row.innings_number),
        int(row.delivery_sequence),
        int(row.wicket_index),
    )

    if count == 0:
        status = "no_fielder_recorded"
        event_min = 0
        event_max = None

    elif count == 1:
        status = "single_fielder_direct_hit_unknown"
        event_min = 6
        event_max = 12

    elif count == 2:
        status = "two_fielders_non_direct"
        event_min = 12
        event_max = 12

    else:
        status = "three_fielders_last_two_unknown"
        event_min = 12
        event_max = 12

    expected_events[event_key] = {
        "fielder_ids": ids,
        "fielder_count": count,
        "attribution_status": status,
        "event_min_points": event_min,
        "event_max_points": event_max,
    }

    for player_id in ids:
        key = (int(row.match_id), player_id)

        if key not in valid_keys:
            raise SystemExit(
                f"Run-out fielder absent from stats: {key}"
            )

        bounds = expected_runout_bounds.setdefault(
            key,
            {
                "minimum": 0,
                "maximum_individual": 0,
            }
        )

        if count == 1:
            bounds["minimum"] += 6
            bounds["maximum_individual"] += 12

        elif count == 2:
            bounds["minimum"] += 6
            bounds["maximum_individual"] += 6

        elif count == 3:
            bounds["maximum_individual"] += 6

assert len(runouts) == 1185
assert named_involvements == 1552
assert fielder_distribution == {
    0: 177,
    1: 477,
    2: 518,
    3: 13,
}

audit_key_columns = [
    "match_id",
    "innings_number",
    "delivery_sequence",
    "wicket_index",
]

if runout_audit.duplicated(audit_key_columns).any():
    raise SystemExit("Duplicate run-out audit event.")

if len(runout_audit) != len(expected_events):
    raise SystemExit("Run-out audit event count mismatch.")

runout_audit["match_id"] = pd.to_numeric(
    runout_audit["match_id"], errors="raise"
).astype("int64")

saved_events = {}

for row in runout_audit.itertuples(index=False):
    key = (
        int(row.match_id),
        int(row.innings_number),
        int(row.delivery_sequence),
        int(row.wicket_index),
    )
    saved_events[key] = row

if set(saved_events) != set(expected_events):
    raise SystemExit("Run-out event keys do not match.")

for key, expected in expected_events.items():
    actual = saved_events[key]

    actual_ids = parse_fielder_ids(actual.fielder_ids_json)

    if actual_ids != expected["fielder_ids"]:
        raise SystemExit(f"Run-out fielder list mismatch: {key}")

    if int(actual.fielder_count) != expected["fielder_count"]:
        raise SystemExit(f"Run-out fielder count mismatch: {key}")

    if actual.attribution_status != expected["attribution_status"]:
        raise SystemExit(f"Run-out attribution mismatch: {key}")

    if int(actual.event_min_points) != expected["event_min_points"]:
        raise SystemExit(f"Run-out minimum mismatch: {key}")

    expected_max = expected["event_max_points"]
    actual_max = actual.event_max_points

    if expected_max is None:
        if pd.notna(actual_max):
            raise SystemExit(f"Unexpected run-out maximum: {key}")
    elif int(actual_max) != expected_max:
        raise SystemExit(f"Run-out maximum mismatch: {key}")

print("Regular run-out events:", len(runouts))
print("Fielder distribution:", fielder_distribution)
print("Named fielder involvements:", named_involvements)
print("Event-level attribution audit: PASSED")

# --------------------------------------------------
# 3. INDEPENDENTLY RECOMPUTE PLAYER RUN-OUT BOUNDS
# --------------------------------------------------

print("\n3. PLAYER-LEVEL RUN-OUT BOUNDS")

expected_min = []
expected_max = []

for row in result[KEYS].itertuples(index=False):
    key = (int(row.match_id), str(row.player_id))

    values = expected_runout_bounds.get(
        key,
        {"minimum": 0, "maximum_individual": 0}
    )

    expected_min.append(values["minimum"])
    expected_max.append(values["maximum_individual"])

def check_numeric(column, expected_values, label):
    actual = pd.to_numeric(
        result[column], errors="coerce"
    ).to_numpy(dtype=float)

    expected = np.asarray(
        expected_values, dtype=float
    )

    if not np.isfinite(actual).all():
        raise SystemExit(f"Non-finite output in {column}")

    if not np.allclose(actual, expected, rtol=0, atol=1e-9):
        mismatch_mask = ~np.isclose(
            actual, expected, rtol=0, atol=1e-9
        )
        mismatches = int(mismatch_mask.sum())
        raise SystemExit(
            f"{label} failed: {mismatches} mismatches"
        )

    print(f"{label}: PASSED")

check_numeric(
    "points_runout_min",
    expected_min,
    "Run-out lower bounds"
)

check_numeric(
    "points_runout_max_individual",
    expected_max,
    "Run-out individual upper bounds"
)

# --------------------------------------------------
# 4. INDEPENDENT SCORING FORMULAS
# --------------------------------------------------

print("\n4. INDEPENDENT SCORING RECOMPUTATION")

def numeric_column(frame, column):
    return pd.to_numeric(
        frame[column], errors="raise"
    ).fillna(0).astype(float).tolist()

runs = numeric_column(source, "batting_runs")
balls = numeric_column(source, "balls_faced")
fours = numeric_column(source, "fours")
sixes = numeric_column(source, "sixes")

wickets_taken = numeric_column(source, "wickets_credited")
lbw_bowled = numeric_column(source, "lbw_bowled_wickets")
bowling_runs = numeric_column(source, "bowling_runs_conceded")
legal_balls = numeric_column(source, "legal_balls_bowled")
dots = numeric_column(source, "bowling_dot_balls")
maidens = numeric_column(source, "maiden_overs_candidate")

catches = numeric_column(source, "catches")
stumpings = numeric_column(source, "stumpings")

ducks = source["dismissed_for_duck"].fillna(False).astype(bool).tolist()
eligible = source["fantasy_eligible_candidate"].astype(bool).tolist()

def independent_milestone(value):
    if value >= 100:
        return 16
    if value >= 75:
        return 12
    if value >= 50:
        return 8
    if value >= 25:
        return 4
    return 0

def independent_strike_rate(runs, balls):
    if balls < 10 or balls <= 0:
        return 0

    rate = round(runs / balls * 100, 2)

    if rate > 170:
        return 6
    if rate >= 150.01:
        return 4
    if rate >= 130 and rate <= 150:
        return 2
    if rate >= 60 and rate <= 70:
        return -2
    if rate >= 50 and rate < 60:
        return -4
    if rate < 50:
        return -6

    return 0

def independent_economy(runs, balls):
    if balls < 12 or balls <= 0:
        return 0

    rate = round(runs / (balls / 6), 2)

    if rate < 5:
        return 6
    if rate < 6:
        return 4
    if rate <= 7:
        return 2
    if 10 <= rate <= 11:
        return -2
    if 11.01 <= rate <= 12:
        return -4
    if rate > 12:
        return -6

    return 0

def independent_haul_highest(wickets):
    if wickets >= 5:
        return 12
    if wickets == 4:
        return 8
    if wickets == 3:
        return 4
    return 0

def independent_haul_cumulative(wickets):
    return (
        (4 if wickets >= 3 else 0)
        + (8 if wickets >= 4 else 0)
        + (12 if wickets >= 5 else 0)
    )

milestone = [independent_milestone(x) for x in runs]

strike_rate = [
    independent_strike_rate(r, b)
    for r, b in zip(runs, balls)
]

economy = [
    independent_economy(r, b)
    for r, b in zip(bowling_runs, legal_balls)
]

haul_highest = [
    independent_haul_highest(x) for x in wickets_taken
]

haul_cumulative = [
    independent_haul_cumulative(x) for x in wickets_taken
]

duck_points = [
    -2 if value else 0 for value in ducks
]

# Every component is independently reconstructed here.
expected_components = {
    "points_batting_runs": runs,
    "points_four_bonus": [x * 4 for x in fours],
    "points_six_bonus": [x * 6 for x in sixes],
    "points_batting_milestone": milestone,
    "points_batting_core": [
        r + f * 4 + s * 6 + m
        for r, f, s, m in zip(runs, fours, sixes, milestone)
    ],
    "points_duck_penalty_if_non_bowler": duck_points,
    "points_strike_rate_if_non_bowler": strike_rate,
    "points_batting_role_adjustment_if_non_bowler": [
        d + sr for d, sr in zip(duck_points, strike_rate)
    ],
    "points_credited_wickets": [x * 30 for x in wickets_taken],
    "points_lbw_bowled_bonus": [x * 8 for x in lbw_bowled],
    "points_dot_balls": dots,
    "points_maiden_overs": [x * 12 for x in maidens],
    "points_economy_rate": economy,
    "points_wicket_haul_highest_tier": haul_highest,
    "points_wicket_haul_cumulative_alternative": haul_cumulative,
    "points_bowling_core_without_haul": [
        w * 30 + l * 8 + d + m * 12 + e
        for w, l, d, m, e in zip(
            wickets_taken, lbw_bowled, dots, maidens, economy
        )
    ],
    "points_catches": [x * 8 for x in catches],
    "points_three_catch_bonus": [
        4 if x >= 3 else 0 for x in catches
    ],
    "points_stumpings": [x * 12 for x in stumpings],
}

expected_components["points_fielding_known"] = [
    c * 8 + (4 if c >= 3 else 0) + s * 12
    for c, s in zip(catches, stumpings)
]

expected_components["points_base_no_role_no_runout_no_haul"] = [
    b + w + f
    for b, w, f in zip(
        expected_components["points_batting_core"],
        expected_components["points_bowling_core_without_haul"],
        expected_components["points_fielding_known"],
    )
]

expected_components["points_base_highest_haul_no_role_no_runout"] = [
    b + h
    for b, h in zip(
        expected_components["points_base_no_role_no_runout_no_haul"],
        haul_highest,
    )
]

expected_components["points_base_cumulative_haul_no_role_no_runout"] = [
    b + h
    for b, h in zip(
        expected_components["points_base_no_role_no_runout_no_haul"],
        haul_cumulative,
    )
]

expected_components["lineup_bonus_candidate_points"] = [
    4 if flag else 0
    for flag in source["reconstructed_starting_xi"].astype(bool)
]

expected_components["substitute_bonus_candidate_points"] = [
    4 if flag else 0
    for flag in source["playing_substitute_bonus_candidate"].astype(bool)
]

for column, expected_values in expected_components.items():
    check_numeric(
        column,
        expected_values,
        column
    )

# --------------------------------------------------
# 5. RECOMPUTE ALL EIGHT SCORE SCENARIOS
# --------------------------------------------------

print("\n5. SCORE SCENARIO VERIFICATION")

base = expected_components[
    "points_base_no_role_no_runout_no_haul"
]

highest_base = expected_components[
    "points_base_highest_haul_no_role_no_runout"
]

cumulative_base = expected_components[
    "points_base_cumulative_haul_no_role_no_runout"
]

role_adjustment = expected_components[
    "points_batting_role_adjustment_if_non_bowler"
]

scenarios = {
    "non_bowler_highest_haul": [
        b + r + lo
        for b, r, lo in zip(highest_base, role_adjustment, expected_min)
    ],
    "bowler_highest_haul": [
        b + lo for b, lo in zip(highest_base, expected_min)
    ],
    "non_bowler_cumulative_haul": [
        b + r + lo
        for b, r, lo in zip(cumulative_base, role_adjustment, expected_min)
    ],
    "bowler_cumulative_haul": [
        b + lo for b, lo in zip(cumulative_base, expected_min)
    ],
}

upper_scenarios = {
    "non_bowler_highest_haul": [
        b + r + hi
        for b, r, hi in zip(
            highest_base, role_adjustment, expected_max
        )
    ],
    "bowler_highest_haul": [
        b + hi for b, hi in zip(highest_base, expected_max)
    ],
    "non_bowler_cumulative_haul": [
        b + r + hi
        for b, r, hi in zip(
            cumulative_base, role_adjustment, expected_max
        )
    ],
    "bowler_cumulative_haul": [
        b + hi for b, hi in zip(cumulative_base, expected_max)
    ],
}

expected_score_columns = []

for name, lower_values in scenarios.items():
    upper_values = upper_scenarios[name]

    for suffix, values in [
        ("lower", lower_values),
        ("upper_individual", upper_values),
    ]:
        column = f"fantasy_points_{name}_{suffix}"
        expected_score_columns.append(column)

        masked = [
            float(value) if is_eligible else np.nan
            for value, is_eligible in zip(values, eligible)
        ]

        actual = pd.to_numeric(
            result[column], errors="coerce"
        ).to_numpy(dtype=float)

        expected = np.asarray(masked, dtype=float)

        if not np.allclose(
            actual, expected,
            rtol=0, atol=1e-9,
            equal_nan=True
        ):
            raise SystemExit(
                f"Independent score mismatch: {column}"
            )

        print(f"{column}: PASSED")

# --------------------------------------------------
# 6. VALIDATE ELIGIBILITY AND BONUS TREATMENT
# --------------------------------------------------

print("\n6. ELIGIBILITY AND BONUS VALIDATION")

ineligible = np.logical_not(np.asarray(eligible, dtype=bool))

for column in expected_score_columns:
    actual = pd.to_numeric(
        result[column], errors="coerce"
    )

    if actual.iloc[ineligible].notna().any():
        raise SystemExit(
            f"Ineligible records have scores in {column}"
        )

    if actual.iloc[~ineligible].isna().any():
        raise SystemExit(
            f"Eligible records have missing scores in {column}"
        )

assert int(result["reconstructed_starting_xi"].sum()) == 27346
assert int(result["playing_substitute_bonus_candidate"].sum()) == 563

assert not result[
    "lineup_bonus_included_in_historical_target"
].astype(bool).any()

assert not result[
    "substitute_bonus_included_in_historical_target"
].astype(bool).any()

print("Eligible score records: PASSED")
print("Ineligible score masking: PASSED")
print("Reconstructed starting-XI bonus exclusion: PASSED")
print("Substitute bonus exclusion: PASSED")

# --------------------------------------------------
# 7. RECONCILE SOURCE TOTALS
# --------------------------------------------------

print("\n7. SOURCE STATISTIC RECONCILIATION")

source_totals = {
    "batting_runs": 381235,
    "fours": 34399,
    "sixes": 15755,
    "wickets_credited": 13460,
    "lbw_bowled_wickets": 3332,
    "bowling_dot_balls": 106302,
    "maiden_overs_candidate": 361,
    "catches": 9720,
    "stumpings": 388,
    "run_out_involvements": 1552,
}

for column, expected_total in source_totals.items():
    actual_total = pd.to_numeric(
        stats[column], errors="raise"
    ).fillna(0).sum()

    if int(actual_total) != expected_total:
        raise SystemExit(
            f"Source total mismatch for {column}: {actual_total}"
        )

    print(f"{column}: PASSED")

# --------------------------------------------------
# 8. SQLITE VALIDATION
# --------------------------------------------------

print("\n8. SQLITE VALIDATION")

with sqlite3.connect(DATABASE) as connection:
    integrity = connection.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    sql_count = connection.execute(
        "SELECT COUNT(*) FROM player_match_fantasy_points"
    ).fetchone()[0]

    sql_keys = pd.read_sql_query(
        "SELECT match_id, player_id FROM player_match_fantasy_points",
        connection,
    )

if integrity != "ok":
    raise SystemExit(f"SQLite integrity failure: {integrity}")

sql_keys["match_id"] = pd.to_numeric(
    sql_keys["match_id"], errors="raise"
).astype("int64")

sql_keys["player_id"] = sql_keys["player_id"].astype("string").str.strip()

if key_set(sql_keys) != key_set(result):
    raise SystemExit("SQLite key set does not match Parquet.")

if sql_count != len(result):
    raise SystemExit("SQLite row count mismatch.")

print("SQLite row count:", sql_count)
print("SQLite key matching: PASSED")
print("SQLite integrity: PASSED")

# --------------------------------------------------
# 9. VERIFY REPORT AND UPDATE STATUS
# --------------------------------------------------

print("\n9. FINAL REPORT VALIDATION")

if report.get("records") != len(result):
    raise SystemExit("Quality report row count mismatch.")

if report.get("fantasy_eligible_records") != 27909:
    raise SystemExit("Quality report eligibility count mismatch.")

if report.get("runout_summary", {}).get("run_out_events") != 1185:
    raise SystemExit("Quality report run-out count mismatch.")

report["status"] = "INDEPENDENTLY_VERIFIED"
report["independent_verification"] = {
    "status": "PASSED",
    "source_key_matching": True,
    "independent_runout_reconstruction": True,
    "independent_component_recalculation": True,
    "all_eight_scenarios_recalculated": True,
    "eligibility_masking": True,
    "bonus_exclusion": True,
    "source_totals_reconciled": True,
    "sqlite_integrity": True,
}

REPORT_PATH.write_text(
    json.dumps(report, indent=2, default=str),
    encoding="utf-8",
)

print("Quality report updated: PASSED")

print("\n========== ALL FANTASY POINTS AUDITS PASSED ==========")
print("Player-match records:", len(result))
print("Fantasy-eligible records:", int(sum(eligible)))
print("Run-out events:", len(runouts))
print("Named fielder involvements:", named_involvements)
print("Scoring scenarios:", len(expected_score_columns))
print("Independent component checks:", len(expected_components))
print("SQLite integrity:", integrity)
print("FINAL STATUS: INDEPENDENTLY VERIFIED")
