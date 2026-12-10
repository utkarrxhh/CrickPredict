import json
from collections import defaultdict, Counter
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed"

players = pd.read_parquet(DATA / "players.parquet")
deliveries = pd.read_parquet(DATA / "deliveries.parquet")
wickets = pd.read_parquet(DATA / "wickets.parquet")
roster = pd.read_parquet(DATA / "match_roster.parquet")

known_ids = set(players["player_id"].dropna())
roster_by_match = {}

for match_id, group in roster.groupby("match_id"):
    roster_by_match[match_id] = set(group["player_id"])

missing = defaultdict(list)
role_counts = Counter()

def record(player_id, name, match_id, role, team):
    if player_id is None or pd.isna(player_id):
        return

    if player_id in known_ids:
        return

    in_roster = player_id in roster_by_match.get(match_id, set())

    missing[player_id].append({
        "name": name,
        "match": match_id,
        "role": role,
        "team": team,
        "in_roster_same_match": in_roster
    })

    role_counts[role] += 1


print("========== PLAYER REGISTRY DIAGNOSTIC ==========")

delivery_roles = [
    ("batter_id", "batter", "batting_team", "batter"),
    ("bowler_id", "bowler", "bowling_team", "bowler"),
    ("non_striker_id", "non_striker", "batting_team", "non-striker")
]

for id_col, name_col, team_col, role in delivery_roles:

    for row in deliveries[
        ["match_id", id_col, name_col, team_col]
    ].itertuples(index=False, name=None):

        match_id, player_id, name, team = row

        record(player_id, name, match_id, role, team)


for row in wickets.itertuples(index=False):

    record(
        row.player_out_id,
        row.player_out,
        row.match_id,
        "dismissed",
        None
    )

    names = json.loads(row.fielder_names_json or "[]")
    ids = json.loads(row.fielder_ids_json or "[]")

    for name, player_id in zip(names, ids):

        record(
            player_id,
            name,
            row.match_id,
            "fielder",
            None
        )


print("\nUNIQUE MISSING PLAYER IDs:", len(missing))

print("\nMISSING EVENTS BY ROLE:")

for role, count in sorted(role_counts.items()):
    unique = sum(
        1 for entries in missing.values()
        if any(entry["role"] == role for entry in entries)
    )
    print(f"{role}: {count} events, {unique} unique players")

print("\nMISSING PLAYER DETAILS:")

for player_id, entries in sorted(missing.items()):

    names = sorted(set(
        entry["name"] for entry in entries
        if entry["name"]
    ))

    roles = sorted(set(
        entry["role"] for entry in entries
    ))

    matches = sorted(set(
        entry["match"] for entry in entries
    ))

    same_match_roster = sum(
        entry["in_roster_same_match"] for entry in entries
    )

    print("\nPlayer ID:", player_id)
    print("Names:", names)
    print("Roles:", roles)
    print("Distinct matches:", len(matches))
    print("Events:", len(entries))
    print("Events where player appears in same-match roster:",
          same_match_roster)
    print("Example match IDs:", matches[:5])

print("\n========== DIAGNOSTIC SUMMARY ==========")
print("Existing player IDs:", len(known_ids))
print("Missing unique IDs:", len(missing))
print("Diagnostic completed without modifying datasets.")
