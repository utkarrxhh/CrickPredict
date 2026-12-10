import json
from collections import Counter
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data/processed"
RAW = BASE / "data/raw/ipl_json"
OUT = DATA / "eda"

stats = pd.read_parquet(DATA / "player_match_stats.parquet")
targets = pd.read_parquet(DATA / "player_match_targets.parquet")
players = pd.read_parquet(DATA / "players.parquet")
deliveries = pd.read_parquet(DATA / "deliveries.parquet")
innings = pd.read_parquet(DATA / "innings.parquet")

print("========== FANTASY TARGET READINESS AUDIT ==========")

print("\n1. MATCH PARTICIPATION AUDIT")

print("Player-match records:", len(stats))
print("Roster-listed records:", int(stats["roster_listed"].sum()))
print(
    "Roster-listed without recorded regular involvement:",
    int((
        stats["roster_listed"]
        & ~stats["participated_regular"]
    ).sum())
)

roster_sizes = Counter()
replacement_types = Counter()
replacement_reasons = Counter()
supersub_count = 0
match_count = 0

for file in RAW.rglob("*.json"):

    match = json.loads(file.read_text(encoding="utf-8"))
    info = match["info"]

    match_count += 1

    for team, names in info["players"].items():
        roster_sizes[len(names)] += 1

    supersub_count += len(info.get("supersubs", {}))

    for innings_data in match.get("innings", []):
        for over in innings_data.get("overs", []):
            for delivery in over.get("deliveries", []):

                replacements = delivery.get("replacements", {})

                for replacement_type in ["match", "role"]:
                    entries = replacements.get(
                        replacement_type, []
                    )

                    for entry in entries:
                        replacement_types[replacement_type] += 1
                        replacement_reasons[
                            entry.get("reason", "unknown")
                        ] += 1

print("Matches inspected:", match_count)
print("Team roster-size distribution:", dict(sorted(roster_sizes.items())))
print("Supersub entries:", supersub_count)
print("Replacement types:", dict(replacement_types))
print("Replacement reasons:", dict(replacement_reasons))


print("\n2. TARGET COLUMN COMPLETENESS")

required_components = [
    "target_bowling_dot_balls",
    "target_lbw_bowled_wickets",
    "target_maiden_overs_candidate"
]

print("Existing target columns:", list(targets.columns))

for column in required_components:
    print(
        column,
        "MISSING" if column not in targets.columns else "AVAILABLE"
    )

print("\n3. BOWLING DOT BALL RECONCILIATION")

delivery_data = deliveries.merge(
    innings[["match_id", "innings_number", "super_over"]],
    on=["match_id", "innings_number"],
    validate="many_to_one"
)

regular = delivery_data[
    ~delivery_data["super_over"].astype(bool)
].copy()

regular["current_dot"] = (
    regular["total_runs"] == 0
)

regular["dream11_dot_candidate"] = (
    (regular["batter_runs"] == 0)
    & (regular["wides"] == 0)
    & (regular["noballs"] == 0)
)

current_dot_total = int(regular["current_dot"].sum())
corrected_dot_total = int(
    regular["dream11_dot_candidate"].sum()
)

print("Current dot-ball count:", current_dot_total)
print("Corrected dot-ball count:", corrected_dot_total)
print("Additional eligible dots:", corrected_dot_total - current_dot_total)

additional_dots = regular[
    regular["dream11_dot_candidate"]
    & ~regular["current_dot"]
]

print("Additional deliveries by extras:")

print(
    additional_dots[
        ["byes", "legbyes", "penalty_extras"]
    ].sum().to_string()
)


print("\n4. MAIDEN OVER RECONCILIATION")

regular["bowler_runs_event"] = (
    regular["batter_runs"]
    + regular["wides"]
    + regular["noballs"]
)

overs = (
    regular.groupby([
        "match_id",
        "innings_number",
        "over_number",
        "bowler_id"
    ])
    .agg(
        legal_balls=("legal_delivery", "sum"),
        team_runs=("total_runs", "sum"),
        bowler_runs=("bowler_runs_event", "sum")
    )
    .reset_index()
)

overs["current_candidate"] = (
    (overs["legal_balls"] == 6)
    & (overs["team_runs"] == 0)
)

overs["corrected_candidate"] = (
    (overs["legal_balls"] == 6)
    & (overs["bowler_runs"] == 0)
)

current_maidens = int(overs["current_candidate"].sum())
corrected_maidens = int(overs["corrected_candidate"].sum())

print("Current maiden candidates:", current_maidens)
print("Corrected maiden candidates:", corrected_maidens)
print("Difference:", corrected_maidens - current_maidens)

changes = overs[
    overs["corrected_candidate"]
    != overs["current_candidate"]
]

print("Overs requiring correction:", len(changes))


print("\n5. PLAYER ROLE AUDIT")

role_fields = [
    column for column in players.columns
    if any(term in column.lower() for term in [
        "role", "wicketkeeper", "keeper",
        "batter", "bowler", "allrounder"
    ])
]

print("Role columns available:", role_fields or "NONE")
print("Players requiring role enrichment:", len(players))


print("\n6. FIELDING DATA LIMITATIONS")

print("Run-out direct-hit classification: NOT AVAILABLE")
print("Run-out participant involvement: AVAILABLE")
print("Catch totals: AVAILABLE")
print("Stumping totals: AVAILABLE")


print("\n7. REPORT GENERATION")

report = {
    "matches_inspected": match_count,
    "roster_size_distribution": dict(roster_sizes),
    "replacement_types": dict(replacement_types),
    "replacement_reasons": dict(replacement_reasons),
    "supersub_entries": supersub_count,
    "required_target_columns_missing": [
        column for column in required_components
        if column not in targets.columns
    ],
    "current_dot_balls": current_dot_total,
    "corrected_dot_ball_candidates": corrected_dot_total,
    "additional_dot_balls": corrected_dot_total - current_dot_total,
    "current_maiden_candidates": current_maidens,
    "corrected_maiden_candidates": corrected_maidens,
    "maiden_overs_requiring_correction": len(changes),
    "player_roles_available": bool(role_fields),
    "run_out_direct_hit_status": "UNKNOWN",
    "status": "AUDIT ONLY - NO DATA MODIFIED"
}

path = OUT / "fantasy_target_readiness.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("Report saved:", path)
print("\n========== TARGET READINESS AUDIT COMPLETE ==========")
print(json.dumps(report, indent=2))
