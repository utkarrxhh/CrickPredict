from collections import Counter, defaultdict
from pathlib import Path
import json
import sqlite3

import pandas as pd


RAW = Path("data/raw/ipl_json")
PROCESSED = Path("data/processed")
DATABASE = PROCESSED / "crickpredict.sqlite"

ELIGIBLE_SUBSTITUTE_REASONS = {
    "impact_player",
    "concussion_substitute",
}

BOOLEAN_COLUMNS = [
    "roster_listed",
    "reconstructed_starting_xi",
    "match_replacement_in",
    "playing_substitute_bonus_candidate",
    "role_replacement_involved",
    "recorded_delivery_participant",
    "participated_regular",
    "participated_super_over",
    "super_over_only_participation",
    "non_roster_participant",
    "fantasy_eligible_candidate",
]


def flag(value):
    if value is None or pd.isna(value):
        return False
    return bool(value)


def normalise_reason(value):
    return (
        str(value or "unknown")
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


print("\n========== INDEPENDENT ELIGIBILITY AUDIT ==========")

eligibility_path = PROCESSED / "player_match_eligibility.parquet"

if not eligibility_path.exists():
    raise SystemExit("Eligibility Parquet file not found.")

eligibility = pd.read_parquet(eligibility_path)
roster = pd.read_parquet(PROCESSED / "match_roster.parquet")
stats = pd.read_parquet(PROCESSED / "player_match_stats.parquet")

if eligibility.duplicated(["match_id", "player_id"]).any():
    raise SystemExit("Duplicate eligibility keys.")

if stats.duplicated(["match_id", "player_id"]).any():
    raise SystemExit("Duplicate source-stat keys.")

required_columns = set(BOOLEAN_COLUMNS + [
    "match_id",
    "player_id",
    "replacement_reasons_json",
    "replacement_out_names_json",
    "role_replacement_reasons_json",
    "replacement_event_count",
    "role_replacement_event_count",
])

missing_columns = required_columns - set(eligibility.columns)

if missing_columns:
    raise SystemExit(
        f"Eligibility dataset missing columns: {sorted(missing_columns)}"
    )

roster_lookup = {}

for row in roster.itertuples(index=False):
    key = (
        int(row.match_id),
        str(row.team),
        str(row.player_name),
    )
    roster_lookup[key] = str(row.player_id)

stats_lookup = {}

for row in stats.itertuples(index=False):
    record = row._asdict()
    key = (int(record["match_id"]), str(record["player_id"]))
    stats_lookup[key] = record

eligibility_lookup = {}

for row in eligibility.itertuples(index=False):
    record = row._asdict()
    key = (int(record["match_id"]), str(record["player_id"]))
    eligibility_lookup[key] = record

expected = {}
starting_counts = Counter()
replacement_reason_counts = Counter()
role_reason_counts = Counter()
team_match_keys = set()

replacement_events_total = 0
role_events_total = 0

print("\n1. RECONSTRUCTING EXPECTED ELIGIBILITY FROM RAW JSON")

for file in sorted(RAW.glob("*.json")):
    match = json.loads(file.read_text(encoding="utf-8"))
    info = match["info"]
    match_id = int(file.stem)

    teams = info["teams"]
    players_by_team = info["players"]
    registry = info.get("registry", {}).get("people", {})

    incoming_by_team = defaultdict(set)
    replacement_by_player = defaultdict(list)
    role_by_player = defaultdict(list)

    for innings in match.get("innings", []):
        for over in innings.get("overs", []):
            for delivery in over.get("deliveries", []):
                replacements = delivery.get("replacements", {}) or {}

                for entry in replacements.get("match", []):
                    incoming = entry.get("in")
                    team = entry.get("team")

                    if not incoming or not team:
                        raise SystemExit(
                            f"Malformed match replacement: {match_id}"
                        )

                    reason = str(entry.get("reason") or "unknown")
                    replacement_events_total += 1
                    replacement_reason_counts[reason] += 1

                    incoming_by_team[team].add(incoming)
                    replacement_by_player[(team, incoming)].append({
                        "reason": reason,
                        "out": entry.get("out"),
                    })

                for entry in replacements.get("role", []):
                    role_events_total += 1
                    reason = str(entry.get("reason") or "unknown")
                    role_reason_counts[reason] += 1
                    team = entry.get("team")

                    for field in ["in", "out"]:
                        name = entry.get(field)
                        if name and team:
                            role_by_player[(team, name)].append({
                                "reason": reason,
                                "role": field,
                            })

    for team in teams:
        names = players_by_team[team]
        roster_names = set(names)
        incoming = incoming_by_team[team]

        if not incoming.issubset(roster_names):
            raise SystemExit(
                f"Incoming replacement is absent from roster: {match_id}, {team}"
            )

        starting = roster_names - incoming
        starting_counts[len(starting)] += 1
        team_match_keys.add((match_id, team))

        if len(starting) != 11:
            raise SystemExit(
                f"Incorrect reconstructed starting XI: {match_id}, {team}"
            )

        for name in names:
            roster_key = (match_id, team, str(name))

            if roster_key not in roster_lookup:
                raise SystemExit(f"Missing processed roster key: {roster_key}")

            player_id = roster_lookup[roster_key]

            if str(registry.get(name)) != player_id:
                raise SystemExit(
                    f"Registry mismatch: {match_id}, {name}"
                )

            key = (match_id, player_id)

            events = replacement_by_player[(team, name)]
            role_events = role_by_player[(team, name)]

            reasons = [event["reason"] for event in events]
            out_names = [event["out"] for event in events]
            role_reasons = [event["reason"] for event in role_events]

            is_starting = name in starting
            is_replacement = bool(events)

            is_playing_substitute = any(
                normalise_reason(reason) in ELIGIBLE_SUBSTITUTE_REASONS
                for reason in reasons
            )

            expected[key] = {
                "roster_listed": True,
                "reconstructed_starting_xi": is_starting,
                "match_replacement_in": is_replacement,
                "playing_substitute_bonus_candidate": is_playing_substitute,
                "replacement_event_count": len(events),
                "replacement_reasons_json": reasons,
                "replacement_out_names_json": out_names,
                "role_replacement_involved": bool(role_events),
                "role_replacement_event_count": len(role_events),
                "role_replacement_reasons_json": role_reasons,
            }

print("Raw matches:", len(list(RAW.glob("*.json"))))
print("Team-match records:", len(team_match_keys))
print("Starting-XI candidate distribution:", dict(starting_counts))
print("Match replacement events:", replacement_events_total)
print("Role replacement events:", role_events_total)

if starting_counts != Counter({11: 2486}):
    raise SystemExit("Starting-XI distribution mismatch.")

if replacement_events_total != 563:
    raise SystemExit("Match replacement event count mismatch.")

if role_events_total != 61:
    raise SystemExit("Role replacement event count mismatch.")

print("\n2. CHECKING ALL SOURCE PLAYER-MATCH KEYS")

for key, stat in stats_lookup.items():
    if key not in expected:
        if flag(stat.get("roster_listed")):
            raise SystemExit(
                f"Source says roster-listed but raw roster is absent: {key}"
            )

        expected[key] = {
            "roster_listed": False,
            "reconstructed_starting_xi": False,
            "match_replacement_in": False,
            "playing_substitute_bonus_candidate": False,
            "replacement_event_count": 0,
            "replacement_reasons_json": [],
            "replacement_out_names_json": [],
            "role_replacement_involved": False,
            "role_replacement_event_count": 0,
            "role_replacement_reasons_json": [],
        }

if set(expected) != set(stats_lookup):
    raise SystemExit("Expected raw/stat keys do not match.")

if set(expected) != set(eligibility_lookup):
    raise SystemExit("Expected eligibility keys do not match saved dataset.")

print("Raw roster/stat key union: PASSED")
print("Eligibility/stat key matching: PASSED")

print("\n3. CHECKING EVERY ELIGIBILITY FLAG")

for key, expected_row in expected.items():
    actual = eligibility_lookup[key]
    stat = stats_lookup[key]

    for column in BOOLEAN_COLUMNS[:5]:
        expected_value = expected_row[column]
        actual_value = flag(actual[column])

        if actual_value != expected_value:
            raise SystemExit(
                f"Eligibility mismatch for {key}, {column}: "
                f"{actual_value} vs {expected_value}"
            )

    for column in [
        "recorded_delivery_participant",
        "participated_regular",
        "participated_super_over",
        "super_over_only_participation",
    ]:
        expected_value = flag(stat.get(column))
        actual_value = flag(actual[column])

        if actual_value != expected_value:
            raise SystemExit(
                f"Participation mismatch for {key}, {column}"
            )

    for column in [
        "replacement_event_count",
        "role_replacement_event_count",
    ]:
        if int(actual[column]) != int(expected_row[column]):
            raise SystemExit(
                f"Replacement count mismatch for {key}, {column}"
            )

    for column in [
        "replacement_reasons_json",
        "replacement_out_names_json",
        "role_replacement_reasons_json",
    ]:
        actual_list = json.loads(actual[column])
        expected_list = expected_row[column]

        if actual_list != expected_list:
            raise SystemExit(
                f"Replacement detail mismatch for {key}, {column}"
            )

    expected_non_roster_participant = (
        not expected_row["roster_listed"]
        and (
            flag(stat.get("recorded_delivery_participant"))
            or flag(stat.get("participated_regular"))
            or flag(stat.get("participated_super_over"))
            or flag(stat.get("super_over_only_participation"))
        )
    )

    if flag(actual["non_roster_participant"]) != expected_non_roster_participant:
        raise SystemExit(f"Non-roster participant mismatch: {key}")

    expected_eligible = (
        expected_row["reconstructed_starting_xi"]
        or expected_row["playing_substitute_bonus_candidate"]
    )

    if flag(actual["fantasy_eligible_candidate"]) != expected_eligible:
        raise SystemExit(f"Fantasy eligibility mismatch: {key}")

print("All eligibility flags: PASSED")
print("Replacement details: PASSED")
print("Participation flags: PASSED")
print("Non-roster exclusions: PASSED")

print("\n4. CHECKING AGGREGATE COUNTS")

starting_total = int(eligibility["reconstructed_starting_xi"].sum())
substitute_total = int(
    eligibility["playing_substitute_bonus_candidate"].sum()
)
roster_total = int(eligibility["roster_listed"].sum())
non_roster_total = int((~eligibility["roster_listed"]).sum())
eligible_total = int(eligibility["fantasy_eligible_candidate"].sum())
non_roster_participants = int(eligibility["non_roster_participant"].sum())

assert len(eligibility) == 28106
assert starting_total == 27346
assert substitute_total == 563
assert roster_total == 27909
assert non_roster_total == 197
assert eligible_total == 27909
assert non_roster_participants == 197

assert not eligibility.loc[
    ~eligibility["roster_listed"],
    "fantasy_eligible_candidate"
].any()

print("Total eligibility records:", len(eligibility))
print("Starting-XI candidates:", starting_total)
print("Playing-substitute candidates:", substitute_total)
print("Roster-listed records:", roster_total)
print("Non-roster records:", non_roster_total)
print("Non-roster participants:", non_roster_participants)
print("Fantasy-eligible candidates:", eligible_total)

print("\n5. VERIFYING SQLITE COPY")

with sqlite3.connect(DATABASE) as connection:
    integrity = connection.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    sql_count = connection.execute(
        "SELECT COUNT(*) FROM player_match_eligibility"
    ).fetchone()[0]

assert integrity == "ok"
assert sql_count == len(eligibility)

print("SQLite integrity:", integrity)
print("SQLite row count:", sql_count)

print("\n========== ALL INDEPENDENT ELIGIBILITY CHECKS PASSED ==========")
