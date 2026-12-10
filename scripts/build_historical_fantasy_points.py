from pathlib import Path
import json
import sqlite3
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crickpredict.fantasy.scoring import (
    batting_milestone_points,
    strike_rate_adjustment,
    economy_rate_adjustment,
    wicket_haul_highest_tier,
    wicket_haul_cumulative,
    runout_player_point_bounds,
)

BASE = ROOT / "data" / "processed"
CONFIG_PATH = ROOT / "configs" / "dream11_t20_scoring_2026-12-04.json"
DATABASE = BASE / "crickpredict.sqlite"

OUTPUT = BASE / "player_match_fantasy_points.parquet"
RUNOUT_OUTPUT = BASE / "runout_attribution_audit.parquet"
REPORT = BASE / "fantasy_points_quality_report.json"
DICTIONARY = ROOT / "docs" / "fantasy_points_data_dictionary.md"

print("\n========== HISTORICAL FANTASY SCORING ENGINE ==========")

# --------------------------------------------------
# 1. LOAD AND VALIDATE INPUTS
# --------------------------------------------------

required = [
    BASE / "player_match_stats.parquet",
    BASE / "player_match_eligibility.parquet",
    BASE / "wickets.parquet",
    BASE / "innings.parquet",
    CONFIG_PATH,
]

for path in required:
    if not path.exists():
        raise SystemExit(f"Required input missing: {path}")

stats = pd.read_parquet(BASE / "player_match_stats.parquet")
eligibility = pd.read_parquet(
    BASE / "player_match_eligibility.parquet"
)
wickets = pd.read_parquet(BASE / "wickets.parquet")
innings = pd.read_parquet(BASE / "innings.parquet")

# Normalise match IDs across all source datasets.
# The statistics Parquet stores match_id as strings, whereas
# eligibility and other tables store it as integers.

for dataset_name, dataset in [
    ("statistics", stats),
    ("eligibility", eligibility),
    ("wickets", wickets),
    ("innings", innings),
]:
    converted = pd.to_numeric(
        dataset["match_id"],
        errors="raise"
    )

    if converted.isna().any():
        raise SystemExit(
            f"Null match_id found in {dataset_name}"
        )

    if (converted % 1 != 0).any():
        raise SystemExit(
            f"Non-integer match_id found in {dataset_name}"
        )

    dataset["match_id"] = converted.astype("int64")

print("Match ID normalisation: PASSED")

config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

print("\n1. SOURCE VALIDATION")
print("Player-match statistics:", len(stats))
print("Eligibility records:", len(eligibility))
print("Wicket records:", len(wickets))

KEYS = ["match_id", "player_id"]

for name, frame in [
    ("statistics", stats),
    ("eligibility", eligibility),
]:
    if frame.duplicated(KEYS).any():
        raise SystemExit(f"Duplicate player-match keys in {name}")

if set(map(tuple, stats[KEYS].itertuples(index=False, name=None))) != set(
    map(tuple, eligibility[KEYS].itertuples(index=False, name=None))
):
    raise SystemExit("Statistics and eligibility keys do not match.")

required_config = {
    "run": 1,
    "boundary_bonus": 4,
    "six_bonus": 6,
    "duck": -2,
}

for key, value in required_config.items():
    if config["batting"].get(key) != value:
        raise SystemExit(f"Unexpected batting scoring configuration: {key}")

if config["bowling"].get("dot_ball") != 1:
    raise SystemExit("Unexpected dot-ball scoring value.")

if config["bowling"].get("wicket_excluding_run_out") != 30:
    raise SystemExit("Unexpected wicket scoring value.")

if config["additional"].get("super_over_points") != 0:
    raise SystemExit("Super Over scoring configuration mismatch.")

history_rules = config["historical_reconstruction"]

for setting in [
    "exclude_super_over_performance",
    "exclude_unverified_lineup_bonus",
    "exclude_unverified_substitute_bonus",
    "exclude_unverified_run_out_fielder_bonus",
]:
    if history_rules.get(setting) is not True:
        raise SystemExit(f"Historical scoring safety rule disabled: {setting}")

eligibility_columns = [
    "match_id",
    "player_id",
    "reconstructed_starting_xi",
    "playing_substitute_bonus_candidate",
    "fantasy_eligible_candidate",
    "non_roster_participant",
]

df = stats.merge(
    eligibility[eligibility_columns],
    on=KEYS,
    how="left",
    validate="one_to_one",
)

if df["fantasy_eligible_candidate"].isna().any():
    raise SystemExit("Missing eligibility flag after merge.")

df["fantasy_eligible_candidate"] = (
    df["fantasy_eligible_candidate"].astype(bool)
)

df["reconstructed_starting_xi"] = (
    df["reconstructed_starting_xi"].astype(bool)
)

df["playing_substitute_bonus_candidate"] = (
    df["playing_substitute_bonus_candidate"].astype(bool)
)

df["non_roster_participant"] = (
    df["non_roster_participant"].astype(bool)
)

eligible = df["fantasy_eligible_candidate"]

starting_count = int(df["reconstructed_starting_xi"].sum())
substitute_count = int(
    df["playing_substitute_bonus_candidate"].sum()
)
eligible_count = int(eligible.sum())

if starting_count != 27346:
    raise SystemExit(f"Starting-XI candidate mismatch: {starting_count}")

if substitute_count != 563:
    raise SystemExit(f"Substitute candidate mismatch: {substitute_count}")

if eligible_count != 27909:
    raise SystemExit(f"Fantasy eligibility mismatch: {eligible_count}")

if (
    df["reconstructed_starting_xi"]
    & df["playing_substitute_bonus_candidate"]
).any():
    raise SystemExit("Starting XI and substitute flags overlap.")

if not (
    df["reconstructed_starting_xi"]
    | df["playing_substitute_bonus_candidate"]
).eq(eligible).all():
    raise SystemExit("Fantasy eligibility flags do not reconcile.")

print("Source keys: PASSED")
print("Scoring configuration: PASSED")
print("Fantasy-eligible candidates:", eligible_count)

# --------------------------------------------------
# 2. PREPARE RUN-OUT ATTRIBUTION
# --------------------------------------------------

print("\n2. RECONSTRUCTING RUN-OUT POINT UNCERTAINTY")

wicket_events = wickets.merge(
    innings[["match_id", "innings_number", "super_over"]],
    on=["match_id", "innings_number"],
    how="left",
    validate="many_to_one",
)

if wicket_events["super_over"].isna().any():
    raise SystemExit("Unmatched innings in wicket data.")

regular_runouts = wicket_events[
    wicket_events["wicket_kind"].eq("run out")
    & ~wicket_events["super_over"].astype(bool)
].copy()

valid_keys = set(
    map(tuple, stats[KEYS].itertuples(index=False, name=None))
)

runout_bounds, runout_audit_rows, runout_summary = (
    runout_player_point_bounds(
        regular_runouts,
        valid_keys,
    )
)

if len(regular_runouts) != 1185:
    raise SystemExit(
        f"Unexpected regular run-out count: {len(regular_runouts)}"
    )

if runout_summary["named_fielder_involvements"] != 1552:
    raise SystemExit("Run-out fielder involvement count mismatch.")

if int(df["run_out_involvements"].sum()) != 1552:
    raise SystemExit("Player-match run-out total mismatch.")

expected_distribution = {
    "0": 177,
    "1": 477,
    "2": 518,
    "3": 13,
}

if runout_summary["fielder_count_distribution"] != expected_distribution:
    raise SystemExit(
        "Unexpected run-out fielder-count distribution: "
        f"{runout_summary['fielder_count_distribution']}"
    )

df["points_runout_min"] = [
    runout_bounds.get((int(row.match_id), str(row.player_id)), {})
    .get("points_runout_min", 0)
    for row in df[KEYS].itertuples(index=False)
]

df["points_runout_max_individual"] = [
    runout_bounds.get((int(row.match_id), str(row.player_id)), {})
    .get("points_runout_max_individual", 0)
    for row in df[KEYS].itertuples(index=False)
]

print("Regular run-outs:", len(regular_runouts))
print("Named fielder involvements:", runout_summary["named_fielder_involvements"])
print("Run-out attribution: PASSED")

# --------------------------------------------------
# 3. PREPARE NUMERIC INPUTS
# --------------------------------------------------

print("\n3. CALCULATING BATTING COMPONENTS")

def num(column):
    return pd.to_numeric(
        df[column],
        errors="raise",
    ).fillna(0)


runs = num("batting_runs").astype(int)
balls = num("balls_faced").astype(int)
fours = num("fours").astype(int)
sixes = num("sixes").astype(int)

wickets_taken = num("wickets_credited").astype(int)
lbw_bowled = num("lbw_bowled_wickets").astype(int)
bowling_runs = num("bowling_runs_conceded").astype(int)
legal_balls = num("legal_balls_bowled").astype(int)
dots = num("bowling_dot_balls").astype(int)
maidens = num("maiden_overs_candidate").astype(int)

catches = num("catches").astype(int)
stumpings = num("stumpings").astype(int)

duck = df["dismissed_for_duck"].fillna(False).astype(bool)

df["points_batting_runs"] = runs
df["points_four_bonus"] = fours * 4
df["points_six_bonus"] = sixes * 6

df["points_batting_milestone"] = [
    batting_milestone_points(value)
    for value in runs
]

df["points_batting_core"] = (
    df["points_batting_runs"]
    + df["points_four_bonus"]
    + df["points_six_bonus"]
    + df["points_batting_milestone"]
)

# Historical role is unknown. These two columns represent a
# non-bowler scenario, not an assertion about player roles.

df["points_duck_penalty_if_non_bowler"] = (
    duck.astype(int) * -2
)

df["points_strike_rate_if_non_bowler"] = [
    strike_rate_adjustment(r, b)
    for r, b in zip(runs, balls)
]

df["points_batting_role_adjustment_if_non_bowler"] = (
    df["points_duck_penalty_if_non_bowler"]
    + df["points_strike_rate_if_non_bowler"]
)

# --------------------------------------------------
# 4. BOWLING COMPONENTS
# --------------------------------------------------

print("\n4. CALCULATING BOWLING COMPONENTS")

df["points_credited_wickets"] = wickets_taken * 30
df["points_lbw_bowled_bonus"] = lbw_bowled * 8
df["points_dot_balls"] = dots
df["points_maiden_overs"] = maidens * 12

df["points_economy_rate"] = [
    economy_rate_adjustment(r, b)
    for r, b in zip(bowling_runs, legal_balls)
]

df["points_wicket_haul_highest_tier"] = [
    wicket_haul_highest_tier(value)
    for value in wickets_taken
]

df["points_wicket_haul_cumulative_alternative"] = [
    wicket_haul_cumulative(value)
    for value in wickets_taken
]

df["points_bowling_core_without_haul"] = (
    df["points_credited_wickets"]
    + df["points_lbw_bowled_bonus"]
    + df["points_dot_balls"]
    + df["points_maiden_overs"]
    + df["points_economy_rate"]
)

# --------------------------------------------------
# 5. FIELDING COMPONENTS
# --------------------------------------------------

print("\n5. CALCULATING FIELDING COMPONENTS")

df["points_catches"] = catches * 8
df["points_three_catch_bonus"] = (catches >= 3).astype(int) * 4
df["points_stumpings"] = stumpings * 12

df["points_fielding_known"] = (
    df["points_catches"]
    + df["points_three_catch_bonus"]
    + df["points_stumpings"]
)

# --------------------------------------------------
# 6. CREATE ROLE AND WICKET-HAUL SCENARIOS
# --------------------------------------------------

print("\n6. BUILDING SCORING SCENARIOS")

# This component score excludes:
# - role-dependent duck and strike-rate adjustments
# - run-out points
# - reconstructed lineup/substitute bonuses

df["points_base_no_role_no_runout_no_haul"] = (
    df["points_batting_core"]
    + df["points_bowling_core_without_haul"]
    + df["points_fielding_known"]
)

# Highest-tier wicket-haul interpretation.

df["points_base_highest_haul_no_role_no_runout"] = (
    df["points_base_no_role_no_runout_no_haul"]
    + df["points_wicket_haul_highest_tier"]
)

# Cumulative wicket-haul interpretation, retained for comparison.

df["points_base_cumulative_haul_no_role_no_runout"] = (
    df["points_base_no_role_no_runout_no_haul"]
    + df["points_wicket_haul_cumulative_alternative"]
)

# Non-bowler scenarios: batter, wicketkeeper or all-rounder.
# Bowler scenarios: no duck penalty or batting strike-rate points.

scenario_definitions = {
    "non_bowler_highest_haul": (
        df["points_base_highest_haul_no_role_no_runout"]
        + df["points_batting_role_adjustment_if_non_bowler"]
    ),
    "bowler_highest_haul": (
        df["points_base_highest_haul_no_role_no_runout"]
    ),
    "non_bowler_cumulative_haul": (
        df["points_base_cumulative_haul_no_role_no_runout"]
        + df["points_batting_role_adjustment_if_non_bowler"]
    ),
    "bowler_cumulative_haul": (
        df["points_base_cumulative_haul_no_role_no_runout"]
    ),
}

# Individual run-out upper bounds are not additive across all fielders
# in an event involving three recorded fielders.

for name, base_score in scenario_definitions.items():
    df[f"fantasy_points_{name}_lower"] = (
        base_score + df["points_runout_min"]
    )

    df[f"fantasy_points_{name}_upper_individual"] = (
        base_score + df["points_runout_max_individual"]
    )

# --------------------------------------------------
# 7. KEEP LINEUP BONUSES SEPARATE
# --------------------------------------------------

print("\n7. RECORDING PARTICIPATION BONUS CANDIDATES")

df["lineup_bonus_candidate_points"] = (
    df["reconstructed_starting_xi"].astype(int) * 4
)

df["substitute_bonus_candidate_points"] = (
    df["playing_substitute_bonus_candidate"].astype(int) * 4
)

df["lineup_bonus_included_in_historical_target"] = False
df["substitute_bonus_included_in_historical_target"] = False

# Per the project's historical scoring configuration, these reconstructed
# bonus candidates are retained for provenance but excluded from the targets.

# --------------------------------------------------
# 8. EXCLUDE INELIGIBLE PLAYER-MATCH TARGETS
# --------------------------------------------------

print("\n8. MASKING INELIGIBLE FANTASY TARGETS")

fantasy_score_columns = [
    column for column in df.columns
    if column.startswith("fantasy_points_")
]

for column in fantasy_score_columns:
    df[column] = pd.to_numeric(df[column], errors="raise").astype("Float64")
    df.loc[~eligible, column] = pd.NA

if df.loc[eligible, fantasy_score_columns].isna().any().any():
    raise SystemExit("Eligible player has missing fantasy score targets.")

if df.loc[~eligible, fantasy_score_columns].notna().any().any():
    raise SystemExit("Ineligible player has a fantasy score target.")

if not df["lineup_bonus_included_in_historical_target"].eq(False).all():
    raise SystemExit("Unverified lineup bonus was included.")

if not df["substitute_bonus_included_in_historical_target"].eq(False).all():
    raise SystemExit("Unverified substitute bonus was included.")

# --------------------------------------------------
# 9. VALIDATE ALL SCORING COMPONENTS
# --------------------------------------------------

print("\n9. VALIDATING SCORING COMPONENTS")

assert int(df["points_batting_runs"].sum()) == 381235
assert int(df["points_four_bonus"].sum()) == 34399 * 4
assert int(df["points_six_bonus"].sum()) == 15755 * 6
assert int(df["points_dot_balls"].sum()) == 106302
assert int(df["points_maiden_overs"].sum()) == 361 * 12
assert int(df["points_credited_wickets"].sum()) == 13460 * 30
assert int(df["points_lbw_bowled_bonus"].sum()) == 3332 * 8
assert int(df["points_catches"].sum()) == 9720 * 8
assert int(df["points_stumpings"].sum()) == 388 * 12

# All score components must be finite.
component_columns = [
    column for column in df.columns
    if column.startswith("points_")
]

component_values = df[component_columns].to_numpy(dtype=float)

if not np.isfinite(component_values).all():
    raise SystemExit("Non-finite scoring component found.")

if df.duplicated(KEYS).any():
    raise SystemExit("Duplicate output player-match keys.")

print("Batting component totals: PASSED")
print("Bowling component totals: PASSED")
print("Fielding component totals: PASSED")
print("Run-out uncertainty: PASSED")
print("Eligibility masking: PASSED")
print("No infinite scoring components: PASSED")

# --------------------------------------------------
# 10. SAVE DATASETS AND REPORT
# --------------------------------------------------

print("\n10. SAVING FANTASY POINTS DATASET")

BASE.mkdir(parents=True, exist_ok=True)
(ROOT / "docs").mkdir(parents=True, exist_ok=True)

df = df.sort_values(
    ["match_date", "match_id", "player_id"],
    kind="stable",
).reset_index(drop=True)

df.to_parquet(OUTPUT, index=False)

runout_audit = pd.DataFrame(runout_audit_rows)
runout_audit.to_parquet(RUNOUT_OUTPUT, index=False)

round_trip = pd.read_parquet(OUTPUT)

if len(round_trip) != len(df):
    raise SystemExit("Fantasy points Parquet row count mismatch.")

if round_trip.duplicated(KEYS).any():
    raise SystemExit("Fantasy points Parquet duplicate keys.")

print("Fantasy points Parquet round-trip: PASSED")
print("Run-out audit Parquet rows:", len(runout_audit))

# --------------------------------------------------
# 11. SAVE QUALITY REPORT
# --------------------------------------------------

report = {
    "status": "BUILT_PENDING_INDEPENDENT_VERIFICATION",
    "rule_name": config["rule_name"],
    "source_config": str(CONFIG_PATH.relative_to(ROOT)),
    "records": int(len(df)),
    "fantasy_eligible_records": int(eligible_count),
    "ineligible_records": int((~eligible).sum()),
    "starting_xi_candidates": starting_count,
    "playing_substitute_candidates": substitute_count,
    "lineup_bonus_included": False,
    "substitute_bonus_included": False,
    "super_over_performance_excluded": True,
    "role_classification": "not inferred; scenario-based",
    "run_out_classification": "uncertain; lower and individual upper bounds",
    "wicket_haul_interpretations": [
        "highest achieved tier",
        "cumulative tier alternative",
    ],
    "runout_summary": runout_summary,
    "scoring_scenarios": fantasy_score_columns,
    "component_columns": component_columns,
    "source_statistics": {
        "batting_runs": int(runs.sum()),
        "fours": int(fours.sum()),
        "sixes": int(sixes.sum()),
        "credited_wickets": int(wickets_taken.sum()),
        "bowling_dot_balls": int(dots.sum()),
        "maiden_overs": int(maidens.sum()),
        "catches": int(catches.sum()),
        "stumpings": int(stumpings.sum()),
        "run_out_involvements": int(df["run_out_involvements"].sum()),
    },
    "files": {
        "fantasy_points": str(OUTPUT.relative_to(ROOT)),
        "runout_audit": str(RUNOUT_OUTPUT.relative_to(ROOT)),
    },
}

REPORT.write_text(
    json.dumps(report, indent=2, default=str),
    encoding="utf-8",
)

# --------------------------------------------------
# 12. UPDATE SQLITE
# --------------------------------------------------

print("\n11. UPDATING SQLITE")

with sqlite3.connect(DATABASE) as connection:
    df.to_sql(
        "player_match_fantasy_points",
        connection,
        if_exists="replace",
        index=False,
    )

    runout_audit.to_sql(
        "runout_attribution_audit",
        connection,
        if_exists="replace",
        index=False,
    )

    integrity = connection.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    sql_count = connection.execute(
        "SELECT COUNT(*) FROM player_match_fantasy_points"
    ).fetchone()[0]

if integrity != "ok":
    raise SystemExit(f"SQLite integrity check failed: {integrity}")

if sql_count != len(df):
    raise SystemExit("SQLite fantasy points row count mismatch.")

print("SQLite integrity:", integrity)
print("SQLite fantasy points rows:", sql_count)

# --------------------------------------------------
# 13. DATA DICTIONARY
# --------------------------------------------------

dictionary = """# Historical Fantasy Points Data Dictionary

## Purpose

This dataset applies the configured current Dream11 T20 scoring rules
to historical IPL player-match performances.

It contains scoring scenarios rather than one falsely precise score
where historical roles, run-out attribution or lineup confirmation
are unavailable.

## Eligibility

- `fantasy_eligible_candidate`: player was roster-listed or a qualifying
  full-match Impact Player / concussion substitute.
- Non-roster participants are retained for provenance but have null
  fantasy-point target columns.
- Starting-XI candidates are reconstructed from Cricsheet replacement
  records and are not represented as independently confirmed official
  Dream11 lineups.

## Batting

- `points_batting_core`: runs, four/six bonuses and highest batting milestone.
- `points_duck_penalty_if_non_bowler`: scenario-only duck penalty.
- `points_strike_rate_if_non_bowler`: scenario-only strike-rate adjustment.

Duck and strike-rate points are not assigned to historical player roles
because the source player dimension does not contain reliable role labels.

## Bowling

- `points_bowling_core_without_haul`: credited wickets, LBW/bowled bonus,
  dot balls, maiden overs and economy-rate adjustment.
- `points_wicket_haul_highest_tier`: highest achieved haul tier.
- `points_wicket_haul_cumulative_alternative`: cumulative sensitivity scenario.

Both haul interpretations are retained because the current official points
table lists the thresholds but does not explicitly document whether
the bonuses stack.

## Fielding and run-outs

- `points_fielding_known`: catches, three-catch bonus and stumpings.
- `points_runout_min`: player-level conservative run-out points.
- `points_runout_max_individual`: maximum individual points possible
  under the recorded fielder involvement, not an additive event total.

Direct-hit status is not available in the source data.
Three-fielder run-outs retain individual attribution uncertainty.

## Scenario targets

The `fantasy_points_*` columns distinguish:
- non-bowler and bowler role scenarios;
- highest-tier and cumulative wicket-haul interpretations;
- conservative run-out point lower bounds;
- individual run-out upper bounds.

The upper bounds for individual players in a three-fielder event must not
be added together.

## Participation bonuses

- `lineup_bonus_candidate_points`: reconstructed starting-XI estimate.
- `substitute_bonus_candidate_points`: qualifying replacement estimate.

These are excluded from historical fantasy-point targets, as required
by the project scoring configuration.

Captain and vice-captain multipliers are not applied.

## Super Overs

Super Over performance is excluded from the scoring targets.

## Outputs

- `data/processed/player_match_fantasy_points.parquet`
- `data/processed/runout_attribution_audit.parquet`
- SQLite: `player_match_fantasy_points`
- SQLite: `runout_attribution_audit`
"""

DICTIONARY.write_text(dictionary, encoding="utf-8")

print("\n========== FANTASY SCORING BUILD COMPLETE ==========")
print("Records:", len(df))
print("Fantasy-eligible records:", eligible_count)
print("Ineligible records:", int((~eligible).sum()))
print("Run-out events:", len(runout_audit))
print("Score scenarios:", len(fantasy_score_columns))
print("Parquet:", OUTPUT)
print("Run-out audit:", RUNOUT_OUTPUT)
print("Quality report:", REPORT)
print("Data dictionary:", DICTIONARY)
print("SQLite integrity:", integrity)
print("\nSTATUS: BUILT; INDEPENDENT VERIFICATION REQUIRED")
