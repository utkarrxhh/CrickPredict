import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data/raw/ipl_json"
DATA = BASE / "data/processed"
OUT = DATA / "eda"

OUT.mkdir(parents=True, exist_ok=True)

print("========== LINEUP AND SCORING VERIFICATION ==========")

match_sizes = Counter()
starting_sizes = Counter()
match_reasons = Counter()
role_reasons = Counter()

lineup_rows = []
substitute_rows = []
exceptions = []

match_replacement_total = 0
role_replacement_total = 0
roster_extra_total = 0
supersub_total = 0
match_count = 0

for file in sorted(RAW.rglob("*.json")):

    match = json.loads(file.read_text(encoding="utf-8"))
    info = match["info"]
    match_id = file.stem

    match_count += 1

    incoming_by_team = defaultdict(set)

    all_match_replacements = []

    for innings in match.get("innings", []):

        for over in innings.get("overs", []):

            for delivery in over.get("deliveries", []):

                replacements = delivery.get("replacements", {})

                for entry in replacements.get("match", []):

                    match_replacement_total += 1

                    team = entry["team"]
                    name = entry["in"]
                    reason = entry.get("reason", "unknown")

                    incoming_by_team[team].add(name)
                    match_reasons[reason] += 1

                    all_match_replacements.append({
                        "match_id": match_id,
                        "team": team,
                        "player_name": name,
                        "replaced_player": entry.get("out"),
                        "reason": reason
                    })

                for entry in replacements.get("role", []):

                    role_replacement_total += 1
                    role_reasons[entry.get("reason", "unknown")] += 1

    supersubs = info.get("supersubs", {})

    if isinstance(supersubs, dict):
        for names in supersubs.values():
            if isinstance(names, list):
                supersub_total += len(names)
            elif names:
                supersub_total += 1

    for team, names in info["players"].items():

        roster = set(names)

        if len(roster) != len(names):
            exceptions.append({
                "match_id": match_id,
                "team": team,
                "problem": "Duplicate roster names"
            })

        incoming = incoming_by_team[team]

        missing_incoming = incoming - roster

        for name in sorted(missing_incoming):
            exceptions.append({
                "match_id": match_id,
                "team": team,
                "problem": "Incoming player absent from roster",
                "player": name
            })

        starting_candidates = roster - incoming

        roster_size = len(roster)
        starting_size = len(starting_candidates)

        match_sizes[roster_size] += 1
        starting_sizes[starting_size] += 1

        roster_extra_total += max(0, roster_size - 11)

        for name in sorted(starting_candidates):
            lineup_rows.append({
                "match_id": match_id,
                "team": team,
                "player_name": name,
                "roster_size": roster_size,
                "incoming_match_replacements": len(incoming),
                "candidate_starting_xi": starting_size == 11
            })

        if starting_size != 11:
            exceptions.append({
                "match_id": match_id,
                "team": team,
                "problem": "Starting XI candidate count not equal to 11",
                "roster_size": roster_size,
                "incoming_replacements": len(incoming),
                "candidate_starting_count": starting_size
            })

    substitute_rows.extend(all_match_replacements)


print("\n1. STARTING XI RECONSTRUCTION")

print("Matches:", match_count)
print("Team-match records:", sum(match_sizes.values()))
print("Roster-size distribution:", dict(sorted(match_sizes.items())))
print("Starting-XI candidate distribution:", dict(sorted(starting_sizes.items())))

print("Full match replacements:", match_replacement_total)
print("Unique additional roster slots:", roster_extra_total)

lineup_valid = (
    sum(starting_sizes.values()) == 2 * match_count
    and starting_sizes == Counter({11: 2 * match_count})
    and not exceptions
)

print(
    "Exactly 11 starting candidates per team:",
    "PASSED" if lineup_valid else "FAILED"
)


print("\n2. REPLACEMENT VERIFICATION")

print("Match replacement reasons:", dict(match_reasons))
print("Role replacement reasons:", dict(role_reasons))
print("Role replacement events:", role_replacement_total)
print("Supersub entries:", supersub_total)

eligible_reasons = {
    "impact_player",
    "concussion_substitute"
}

eligible_subs = [
    row for row in substitute_rows
    if row["reason"] in eligible_reasons
]

print("Potential Dream11 substitute bonus entrants:",
      len(eligible_subs))

print(
    "Every incoming replacement exists in its team's roster:",
    "PASSED" if not exceptions else "FAILED"
)


print("\n3. DOT-BALL VERIFICATION")

deliveries = pd.read_parquet(
    DATA / "deliveries.parquet"
)

innings = pd.read_parquet(
    DATA / "innings.parquet"
)

d = deliveries.merge(
    innings[
        ["match_id", "innings_number", "super_over"]
    ],
    on=["match_id", "innings_number"],
    how="left",
    validate="many_to_one"
)

regular = d.loc[~d["super_over"].astype(bool)].copy()

legal = (
    (regular["wides"] == 0)
    & (regular["noballs"] == 0)
)

no_batter_runs = regular["batter_runs"] == 0

bye_or_legbye = (
    (regular["byes"] > 0)
    | (regular["legbyes"] > 0)
)

penalty_only = (
    (regular["penalty_extras"] > 0)
    & ~bye_or_legbye
)

strict_dot = (
    legal
    & no_batter_runs
    & (regular["total_runs"] == 0)
)

batter_zero_candidate = (
    legal
    & no_batter_runs
)

dream11_dot_candidate = (
    legal
    & no_batter_runs
    & (
        (regular["total_runs"] == 0)
        | bye_or_legbye
    )
)

penalty_only_count = int(
    (batter_zero_candidate & penalty_only).sum()
)

print("Strict zero-team-run dots:", int(strict_dot.sum()))
print("All no-batter-run legal candidates:",
      int(batter_zero_candidate.sum()))
print("Penalty-only candidates:", penalty_only_count)
print("Dream11 bye/legbye-inclusive candidates:",
      int(dream11_dot_candidate.sum()))

print("Eligible bye/legbye deliveries included:",
      int((dream11_dot_candidate & bye_or_legbye).sum()))

print("Penalty-only deliveries excluded:",
      int(
          (
              batter_zero_candidate
              & penalty_only
              & ~dream11_dot_candidate
          ).sum()
      )
)


print("\n4. MAIDEN OVER VERIFICATION")

regular["bowler_runs_event"] = (
    regular["batter_runs"]
    + regular["wides"]
    + regular["noballs"]
)

over_stats = (
    regular.groupby([
        "match_id",
        "innings_number",
        "over_number",
        "bowler_id"
    ])
    .agg(
        legal_balls=("legal_delivery", "sum"),
        bowler_runs=("bowler_runs_event", "sum"),
        team_runs=("total_runs", "sum"),
        byes=("byes", "sum"),
        legbyes=("legbyes", "sum")
    )
    .reset_index()
)

strict_maiden = (
    (over_stats["legal_balls"] == 6)
    & (over_stats["team_runs"] == 0)
)

corrected_maiden = (
    (over_stats["legal_balls"] == 6)
    & (over_stats["bowler_runs"] == 0)
)

print("Strict zero-team-run maidens:", int(strict_maiden.sum()))
print("Zero-bowler-run completed maidens:",
      int(corrected_maiden.sum()))

print(
    "Maidens containing byes/legbyes:",
    int(
        (
            corrected_maiden
            & (over_stats["team_runs"] > 0)
        ).sum()
    )
)


print("\n5. SAVING AUDIT FILES")

lineup_df = pd.DataFrame(lineup_rows)

lineup_df.to_csv(
    OUT / "starting_xi_candidates.csv",
    index=False
)

sub_df = pd.DataFrame(substitute_rows)

sub_df.to_csv(
    OUT / "match_replacement_candidates.csv",
    index=False
)

report = {
    "matches": match_count,
    "team_match_records": sum(match_sizes.values()),
    "roster_size_distribution": dict(match_sizes),
    "starting_candidate_distribution": dict(starting_sizes),
    "match_replacements": match_replacement_total,
    "role_replacements": role_replacement_total,
    "match_replacement_reasons": dict(match_reasons),
    "role_replacement_reasons": dict(role_reasons),
    "eligible_substitute_candidate_count": len(eligible_subs),
    "supersub_entries": supersub_total,
    "extra_roster_slots": roster_extra_total,
    "lineup_reconstruction_valid": lineup_valid,
    "lineup_exceptions": exceptions,
    "strict_dot_balls": int(strict_dot.sum()),
    "dot_ball_candidates_including_byes_legbyes": int(
        dream11_dot_candidate.sum()
    ),
    "penalty_only_candidates": penalty_only_count,
    "strict_zero_team_run_maidens": int(strict_maiden.sum()),
    "zero_bowler_run_maidens": int(corrected_maiden.sum()),
    "status": "AUDIT ONLY"
}

(DATA / "lineup_and_scoring_verification.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL RESULT ==========")
print("Lineup reconstruction:",
      "PASSED" if lineup_valid else "REQUIRES REVIEW")
print("Exceptions:", len(exceptions))
print("Reports saved.")
print("No existing datasets modified.")

print("\nAUDIT COMPLETED")
