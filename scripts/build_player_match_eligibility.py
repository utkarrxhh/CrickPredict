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

STAT_BOOLEAN_COLUMNS = [
    "recorded_delivery_participant",
    "participated_regular",
    "participated_super_over",
    "super_over_only_participation",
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


def safe_value(value, fallback):
    if value is None:
        return fallback
    try:
        if pd.isna(value):
            return fallback
    except (TypeError, ValueError):
        pass
    return value


print("\n========== PLAYER-MATCH ELIGIBILITY BUILDER ==========")

for path in [
    RAW,
    PROCESSED / "matches.parquet",
    PROCESSED / "match_roster.parquet",
    PROCESSED / "player_match_stats.parquet",
]:
    if not path.exists():
        raise SystemExit(f"Required source missing: {path}")

matches = pd.read_parquet(PROCESSED / "matches.parquet")
roster = pd.read_parquet(PROCESSED / "match_roster.parquet")
stats = pd.read_parquet(PROCESSED / "player_match_stats.parquet")

raw_files = sorted(RAW.glob("*.json"))

if len(raw_files) != len(matches):
    raise SystemExit(
        f"Raw match count mismatch: {len(raw_files)} vs {len(matches)}"
    )

if roster.duplicated(
    ["match_id", "team", "player_name"]
).any():
    raise SystemExit("Duplicate match-roster keys detected.")

if roster.duplicated(["match_id", "player_id"]).any():
    raise SystemExit("Duplicate roster player-match keys detected.")

if stats.duplicated(["match_id", "player_id"]).any():
    raise SystemExit("Duplicate player-match statistics keys detected.")

roster_lookup = {}

for row in roster.itertuples(index=False):
    key = (
        int(row.match_id),
        str(row.team),
        str(row.player_name),
    )
    roster_lookup[key] = {
        "player_id": str(row.player_id),
        "player_name": str(row.player_name),
    }

stats_lookup = {}

for row in stats.itertuples(index=False):
    record = row._asdict()
    key = (int(record["match_id"]), str(record["player_id"]))
    stats_lookup[key] = record

matches_lookup = {
    int(row["match_id"]): row
    for row in matches.to_dict(orient="records")
}

eligibility_rows = {}
starting_counts = Counter()
roster_size_counts = Counter()
replacement_reason_counts = Counter()
role_replacement_reason_counts = Counter()

team_match_keys = set()
replacement_event_count = 0
role_replacement_event_count = 0
unknown_replacement_reasons = Counter()

print("\n1. READING RAW MATCH AND REPLACEMENT RECORDS")

for file in raw_files:
    match = json.loads(file.read_text(encoding="utf-8"))
    info = match["info"]
    match_id = int(file.stem)

    if match_id not in matches_lookup:
        raise SystemExit(f"Match missing from processed table: {match_id}")

    teams = info["teams"]
    players_by_team = info["players"]
    registry = info.get("registry", {}).get("people", {})

    if len(teams) != 2:
        raise SystemExit(f"Unexpected team count in match {match_id}")

    incoming_by_team = defaultdict(set)
    replacement_by_player = defaultdict(list)
    role_by_player = defaultdict(list)

    for innings in match.get("innings", []):
        for over in innings.get("overs", []):
            for delivery in over.get("deliveries", []):
                replacement_data = delivery.get("replacements", {}) or {}

                for entry in replacement_data.get("match", []):
                    incoming = entry.get("in")
                    team = entry.get("team")

                    if not incoming or not team:
                        raise SystemExit(
                            f"Incomplete match replacement in {match_id}"
                        )

                    reason = str(entry.get("reason") or "unknown")
                    reason_normalised = normalise_reason(reason)

                    replacement_event_count += 1
                    replacement_reason_counts[reason] += 1

                    incoming_by_team[team].add(incoming)

                    replacement_by_player[(team, incoming)].append({
                        "reason": reason,
                        "reason_normalised": reason_normalised,
                        "out": entry.get("out"),
                    })

                    if reason_normalised not in ELIGIBLE_SUBSTITUTE_REASONS:
                        unknown_replacement_reasons[reason] += 1

                for entry in replacement_data.get("role", []):
                    role_replacement_event_count += 1
                    reason = str(entry.get("reason") or "unknown")
                    role_replacement_reason_counts[reason] += 1

                    team = entry.get("team")

                    for field in ["in", "out"]:
                        name = entry.get(field)
                        if name and team:
                            role_by_player[(team, name)].append({
                                "reason": reason,
                                "role": field,
                            })

    if set(players_by_team) != set(teams):
        raise SystemExit(
            f"Team roster keys do not match teams in {match_id}"
        )

    match_metadata = matches_lookup[match_id]
    match_date = match_metadata["match_date"]
    season = match_metadata["season"]

    for team in teams:
        names = players_by_team[team]

        if len(names) != len(set(names)):
            raise SystemExit(
                f"Duplicate player names in roster: {match_id}, {team}"
            )

        roster_names = set(names)
        incoming = incoming_by_team[team]

        if not incoming.issubset(roster_names):
            missing = sorted(incoming - roster_names)
            raise SystemExit(
                f"Incoming replacement absent from roster: "
                f"{match_id}, {team}, {missing}"
            )

        starting_candidates = roster_names - incoming

        roster_size_counts[len(roster_names)] += 1
        starting_counts[len(starting_candidates)] += 1
        team_match_keys.add((match_id, team))

        if len(starting_candidates) != 11:
            raise SystemExit(
                f"Expected 11 starting candidates; got "
                f"{len(starting_candidates)} in {match_id}, {team}"
            )

        opponent = next(t for t in teams if t != team)

        for name in names:
            roster_key = (match_id, team, str(name))

            if roster_key not in roster_lookup:
                raise SystemExit(
                    f"Raw roster player missing from match_roster: "
                    f"{roster_key}"
                )

            player_id = roster_lookup[roster_key]["player_id"]

            registry_id = registry.get(name)

            if registry_id is None:
                raise SystemExit(
                    f"Missing Cricsheet registry ID: {match_id}, {name}"
                )

            if str(registry_id) != player_id:
                raise SystemExit(
                    f"Registry ID mismatch for {match_id}, {name}: "
                    f"{registry_id} vs {player_id}"
                )

            key = (match_id, player_id)

            if key not in stats_lookup:
                raise SystemExit(
                    f"Roster player missing from player-match statistics: "
                    f"{key}"
                )

            stat = stats_lookup[key]

            if not flag(stat.get("roster_listed")):
                raise SystemExit(
                    f"Roster mismatch in player-match statistics: {key}"
                )

            replacement_events = replacement_by_player[(team, name)]
            role_events = role_by_player[(team, name)]

            reasons = [
                event["reason"]
                for event in replacement_events
            ]

            eligible_substitute = any(
                event["reason_normalised"] in ELIGIBLE_SUBSTITUTE_REASONS
                for event in replacement_events
            )

            is_starting_candidate = name in starting_candidates

            if is_starting_candidate and replacement_events:
                raise SystemExit(
                    f"Starting candidate also listed as incoming replacement: "
                    f"{match_id}, {name}"
                )

            if not is_starting_candidate and not replacement_events:
                raise SystemExit(
                    f"Roster player is neither starting candidate nor "
                    f"recorded match replacement: {match_id}, {name}"
                )

            is_eligible = (
                is_starting_candidate or eligible_substitute
            )

            team_name = safe_value(stat.get("team"), team)
            opponent_name = safe_value(stat.get("opponent"), opponent)

            row = {
                "match_id": match_id,
                "match_date": match_date,
                "season": season,
                "player_id": player_id,
                "player_name": str(name),
                "team": team_name,
                "opponent": opponent_name,
                "source_team_name": team,
                "roster_listed": True,
                "reconstructed_starting_xi": is_starting_candidate,
                "match_replacement_in": bool(replacement_events),
                "playing_substitute_bonus_candidate": eligible_substitute,
                "replacement_event_count": len(replacement_events),
                "replacement_reason": (
                    "; ".join(sorted(set(reasons))) if reasons else None
                ),
                "replacement_reasons_json": json.dumps(reasons),
                "replacement_out_names_json": json.dumps([
                    event["out"] for event in replacement_events
                ]),
                "role_replacement_involved": bool(role_events),
                "role_replacement_event_count": len(role_events),
                "role_replacement_reasons_json": json.dumps([
                    event["reason"] for event in role_events
                ]),
                "recorded_delivery_participant": flag(
                    stat.get("recorded_delivery_participant")
                ),
                "participated_regular": flag(
                    stat.get("participated_regular")
                ),
                "participated_super_over": flag(
                    stat.get("participated_super_over")
                ),
                "super_over_only_participation": flag(
                    stat.get("super_over_only_participation")
                ),
                "non_roster_participant": False,
                "fantasy_eligible_candidate": is_eligible,
                "eligibility_exclusion_reason": (
                    None if is_eligible
                    else "unrecognised_match_replacement_reason"
                ),
                "lineup_reconstruction_method": (
                    "Cricsheet info.players minus incoming "
                    "delivery-level replacements.match entrants"
                ),
            }

            eligibility_rows[key] = row

print("Raw matches:", len(raw_files))
print("Team-match records:", len(team_match_keys))
print("Roster-listed player-match records:", len(eligibility_rows))
print("Starting-XI candidate distribution:", dict(starting_counts))
print("Full-match replacement events:", replacement_event_count)
print("Replacement reasons:", dict(replacement_reason_counts))
print("Role-replacement events:", role_replacement_event_count)

if unknown_replacement_reasons:
    raise SystemExit(
        "Unrecognised match replacement reasons require review: "
        f"{dict(unknown_replacement_reasons)}"
    )

print("\n2. ADDING NON-ROSTER STAT PARTICIPANTS")

non_roster_rows = 0

for key, stat in stats_lookup.items():
    if key in eligibility_rows:
        continue

    if flag(stat.get("roster_listed")):
        raise SystemExit(
            f"Stats say roster-listed but no raw roster row exists: {key}"
        )

    recorded = flag(stat.get("recorded_delivery_participant"))
    regular = flag(stat.get("participated_regular"))
    super_over = flag(stat.get("participated_super_over"))
    super_over_only = flag(stat.get("super_over_only_participation"))

    non_roster_participant = (
        recorded or regular or super_over or super_over_only
    )

    row = {
        "match_id": key[0],
        "match_date": stat.get("match_date"),
        "season": stat.get("season"),
        "player_id": key[1],
        "player_name": stat.get("player_name"),
        "team": stat.get("team"),
        "opponent": stat.get("opponent"),
        "source_team_name": None,
        "roster_listed": False,
        "reconstructed_starting_xi": False,
        "match_replacement_in": False,
        "playing_substitute_bonus_candidate": False,
        "replacement_event_count": 0,
        "replacement_reason": None,
        "replacement_reasons_json": "[]",
        "replacement_out_names_json": "[]",
        "role_replacement_involved": False,
        "role_replacement_event_count": 0,
        "role_replacement_reasons_json": "[]",
        "recorded_delivery_participant": recorded,
        "participated_regular": regular,
        "participated_super_over": super_over,
        "super_over_only_participation": super_over_only,
        "non_roster_participant": non_roster_participant,
        "fantasy_eligible_candidate": False,
        "eligibility_exclusion_reason": (
            "not_listed_in_match_roster_or_qualifying_replacement"
        ),
        "lineup_reconstruction_method": (
            "Not present in Cricsheet info.players roster"
        ),
    }

    eligibility_rows[key] = row
    non_roster_rows += 1

eligibility = pd.DataFrame(eligibility_rows.values())

eligibility = eligibility.sort_values(
    ["match_date", "match_id", "player_id"],
    kind="stable"
).reset_index(drop=True)

print("Non-roster stat records added:", non_roster_rows)

print("\n3. VALIDATING ELIGIBILITY RECORDS")

if eligibility.duplicated(["match_id", "player_id"]).any():
    raise SystemExit("Duplicate eligibility keys detected.")

if len(eligibility) != len(stats):
    raise SystemExit(
        f"Eligibility/stat row mismatch: {len(eligibility)} vs {len(stats)}"
    )

if len(eligibility) != 28106:
    raise SystemExit(f"Unexpected eligibility row count: {len(eligibility)}")

if len(team_match_keys) != 2486:
    raise SystemExit(f"Unexpected team-match count: {len(team_match_keys)}")

if len(eligibility[eligibility["roster_listed"]]) != 27909:
    raise SystemExit("Unexpected roster-listed record count.")

if non_roster_rows != 197:
    raise SystemExit(f"Expected 197 non-roster rows, got {non_roster_rows}")

if replacement_event_count != 563:
    raise SystemExit(
        f"Expected 563 full-match replacement events, "
        f"got {replacement_event_count}"
    )

if role_replacement_event_count != 61:
    raise SystemExit(
        f"Expected 61 role-replacement events, "
        f"got {role_replacement_event_count}"
    )

if starting_counts != Counter({11: 2486}):
    raise SystemExit("Starting-XI candidate count validation failed.")

starting_total = int(eligibility["reconstructed_starting_xi"].sum())
substitute_total = int(
    eligibility["playing_substitute_bonus_candidate"].sum()
)
eligible_total = int(eligibility["fantasy_eligible_candidate"].sum())
non_roster_participants = int(eligibility["non_roster_participant"].sum())

if starting_total != 27346:
    raise SystemExit(f"Unexpected starting candidate total: {starting_total}")

if substitute_total != 563:
    raise SystemExit(f"Unexpected substitute candidate total: {substitute_total}")

if eligible_total != 27909:
    raise SystemExit(f"Unexpected fantasy-eligible candidate total: {eligible_total}")

if non_roster_participants != 197:
    raise SystemExit(
        f"Unexpected non-roster participant total: {non_roster_participants}"
    )

if eligibility.loc[
    ~eligibility["roster_listed"],
    "fantasy_eligible_candidate"
].any():
    raise SystemExit("A non-roster record is marked fantasy-eligible.")

print("Unique player-match keys: PASSED")
print("Starting-XI candidates: PASSED")
print("Eligible substitute candidates: PASSED")
print("Non-roster exclusion: PASSED")
print("Roster/stat key coverage: PASSED")

print("\n4. SAVING ELIGIBILITY DATASET")

PROCESSED.mkdir(parents=True, exist_ok=True)

output = PROCESSED / "player_match_eligibility.parquet"
report_path = PROCESSED / "player_match_eligibility_report.json"

eligibility.to_parquet(output, index=False)

round_trip = pd.read_parquet(output)

if len(round_trip) != len(eligibility):
    raise SystemExit("Parquet round-trip row count mismatch.")

if set(map(
    tuple,
    round_trip[["match_id", "player_id"]].itertuples(
        index=False, name=None
    )
)) != set(map(
    tuple,
    eligibility[["match_id", "player_id"]].itertuples(
        index=False, name=None
    )
)):
    raise SystemExit("Parquet round-trip key mismatch.")

report = {
    "status": "BUILT_PENDING_INDEPENDENT_VERIFICATION",
    "matches": len(raw_files),
    "team_match_records": len(team_match_keys),
    "eligibility_records": len(eligibility),
    "roster_listed_records": int(eligibility["roster_listed"].sum()),
    "starting_xi_candidates": starting_total,
    "starting_candidate_distribution": {
        str(key): int(value)
        for key, value in starting_counts.items()
    },
    "match_replacement_events": replacement_event_count,
    "match_replacement_reasons": dict(replacement_reason_counts),
    "playing_substitute_bonus_candidates": substitute_total,
    "role_replacement_events": role_replacement_event_count,
    "role_replacement_reasons": dict(role_replacement_reason_counts),
    "non_roster_stat_records": non_roster_rows,
    "non_roster_participants": non_roster_participants,
    "fantasy_eligible_candidates": eligible_total,
    "unknown_match_replacement_reasons": dict(unknown_replacement_reasons),
    "lineup_reconstruction": (
        "Cricsheet info.players minus incoming delivery-level "
        "replacements.match entrants"
    ),
}

report_path.write_text(
    json.dumps(report, indent=2, default=str),
    encoding="utf-8"
)

print("Parquet round-trip: PASSED")

print("\n5. UPDATING SQLITE")

with sqlite3.connect(DATABASE) as connection:
    eligibility.to_sql(
        "player_match_eligibility",
        connection,
        if_exists="replace",
        index=False
    )

    integrity = connection.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    table_count = connection.execute(
        "SELECT COUNT(*) FROM player_match_eligibility"
    ).fetchone()[0]

if integrity != "ok":
    raise SystemExit(f"SQLite integrity failure: {integrity}")

if table_count != len(eligibility):
    raise SystemExit("SQLite eligibility row count mismatch.")

print("SQLite row count:", table_count)
print("SQLite integrity:", integrity)

print("\n========== ELIGIBILITY BUILD SUCCESSFUL ==========")
print("Rows:", len(eligibility))
print("Starting-XI candidates:", starting_total)
print("Playing-substitute candidates:", substitute_total)
print("Non-roster participants:", non_roster_participants)
print("Fantasy-eligible candidates:", eligible_total)
print("Parquet:", output)
print("Report:", report_path)
print("SQLite table: player_match_eligibility")
print("Status: BUILT; INDEPENDENT AUDIT REQUIRED")
