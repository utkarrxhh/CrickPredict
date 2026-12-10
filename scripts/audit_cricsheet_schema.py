import json
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "raw" / "ipl_json"
OUTPUT_JSON = BASE_DIR / "data" / "interim" / "cricsheet_schema_audit.json"
OUTPUT_MD = BASE_DIR / "docs" / "cricsheet_schema_audit.md"

files = sorted(DATA_DIR.rglob("*.json"))

if not files:
    raise FileNotFoundError(
        f"No JSON files found in {DATA_DIR}"
    )

top_level_keys = Counter()
info_keys = Counter()
innings_keys = Counter()
over_keys = Counter()
delivery_keys = Counter()
extras_keys = Counter()
wicket_keys = Counter()

versions = Counter()
seasons = Counter()
teams = Counter()
venues = Counter()
match_types = Counter()
genders = Counter()
toss_decisions = Counter()
wicket_kinds = Counter()

total_innings = 0
total_deliveries = 0
total_legal_deliveries = 0
total_runs = 0
total_batter_runs = 0
total_extra_runs = 0
total_wickets = 0

super_over_innings = 0
target_innings = 0
powerplay_innings = 0
penalty_run_innings = 0
forfeited_innings = 0

non_boundary_deliveries = 0
replacement_deliveries = 0
review_deliveries = 0

missing_delivery_fields = Counter()
run_total_mismatches = []
invalid_innings_teams = []
invalid_delivery_records = []

match_dates = []
match_delivery_counts = []

required_delivery_fields = {
    "actual_delivery",
    "batter",
    "bowler",
    "non_striker",
    "runs"
}

for file_index, file_path in enumerate(files, start=1):

    with file_path.open(encoding="utf-8") as source:
        match = json.load(source)

    top_level_keys.update(match.keys())

    meta = match.get("meta", {})
    info = match.get("info", {})

    versions[str(meta.get("data_version", "missing"))] += 1
    info_keys.update(info.keys())

    seasons[str(info.get("season", "missing"))] += 1
    match_types[str(info.get("match_type", "missing"))] += 1
    genders[str(info.get("gender", "missing"))] += 1

    teams.update(info.get("teams", []))

    if info.get("venue"):
        venues[info["venue"]] += 1

    toss = info.get("toss", {})
    if toss.get("decision"):
        toss_decisions[toss["decision"]] += 1

    for date in info.get("dates", []):
        match_dates.append(str(date))

    deliveries_in_match = 0
    known_teams = set(info.get("teams", []))

    for innings_number, innings in enumerate(
        match.get("innings", []), start=1
    ):

        total_innings += 1
        innings_keys.update(innings.keys())

        batting_team = innings.get("team")

        if batting_team not in known_teams:
            invalid_innings_teams.append({
                "file": file_path.name,
                "team": batting_team
            })

        if innings.get("super_over") is True:
            super_over_innings += 1

        if "target" in innings:
            target_innings += 1

        if "powerplays" in innings:
            powerplay_innings += 1

        if "penalty_runs" in innings:
            penalty_run_innings += 1

        if innings.get("forfeited") is True:
            forfeited_innings += 1

        for over in innings.get("overs", []):

            over_keys.update(over.keys())

            for delivery in over.get("deliveries", []):

                total_deliveries += 1
                deliveries_in_match += 1

                delivery_keys.update(delivery.keys())

                for field in required_delivery_fields:
                    if field not in delivery:
                        missing_delivery_fields[field] += 1

                runs = delivery.get("runs", {})

                if not isinstance(runs, dict):
                    invalid_delivery_records.append(file_path.name)
                    continue

                batter_runs = runs.get("batter")
                extra_runs = runs.get("extras")
                delivery_total = runs.get("total")

                if not all(
                    isinstance(value, int) and value >= 0
                    for value in [
                        batter_runs, extra_runs, delivery_total
                    ]
                ):
                    invalid_delivery_records.append(file_path.name)
                    continue

                total_batter_runs += batter_runs
                total_extra_runs += extra_runs
                total_runs += delivery_total

                if delivery_total != batter_runs + extra_runs:
                    run_total_mismatches.append({
                        "file": file_path.name,
                        "innings": innings_number,
                        "over": over.get("over"),
                        "batter_runs": batter_runs,
                        "extra_runs": extra_runs,
                        "total": delivery_total
                    })

                extras = delivery.get("extras", {})
                extras_keys.update(extras.keys())

                if not extras.get("wides") and not extras.get("noballs"):
                    total_legal_deliveries += 1

                if runs.get("non_boundary") is True:
                    non_boundary_deliveries += 1

                if "replacements" in delivery:
                    replacement_deliveries += 1

                if "review" in delivery:
                    review_deliveries += 1

                for wicket in delivery.get("wickets", []):

                    total_wickets += 1
                    wicket_keys.update(wicket.keys())

                    kind = wicket.get("kind", "missing")
                    wicket_kinds[kind] += 1

    match_delivery_counts.append({
        "match": file_path.stem,
        "deliveries": deliveries_in_match
    })

    if file_index % 250 == 0:
        print(f"Audited {file_index}/{len(files)} matches")


summary = {
    "matches": len(files),
    "innings": total_innings,
    "deliveries": total_deliveries,
    "legal_deliveries": total_legal_deliveries,
    "total_runs": total_runs,
    "batter_runs": total_batter_runs,
    "extra_runs": total_extra_runs,
    "wickets": total_wickets,
    "super_over_innings": super_over_innings,
    "target_innings": target_innings,
    "powerplay_innings": powerplay_innings,
    "penalty_run_innings": penalty_run_innings,
    "forfeited_innings": forfeited_innings,
    "non_boundary_deliveries": non_boundary_deliveries,
    "replacement_deliveries": replacement_deliveries,
    "review_deliveries": review_deliveries,
    "date_range": {
        "first": min(match_dates) if match_dates else None,
        "last": max(match_dates) if match_dates else None
    },
    "season_counts": dict(sorted(seasons.items())),
    "team_match_appearances": dict(sorted(teams.items())),
    "venue_match_counts": dict(sorted(venues.items())),
    "match_types": dict(sorted(match_types.items())),
    "genders": dict(sorted(genders.items())),
    "json_data_versions": dict(sorted(versions.items())),
    "toss_decisions": dict(sorted(toss_decisions.items())),
    "wicket_kinds": dict(sorted(wicket_kinds.items())),
    "schema_fields": {
        "top_level": sorted(top_level_keys),
        "info": sorted(info_keys),
        "innings": sorted(innings_keys),
        "over": sorted(over_keys),
        "delivery": sorted(delivery_keys),
        "extras": sorted(extras_keys),
        "wicket": sorted(wicket_keys)
    },
    "quality_checks": {
        "missing_delivery_fields": dict(missing_delivery_fields),
        "run_total_mismatch_count": len(run_total_mismatches),
        "invalid_delivery_record_count": len(invalid_delivery_records),
        "invalid_innings_team_count": len(invalid_innings_teams)
    }
}

OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_MD.parent.mkdir(parents=True, exist_ok=True)

OUTPUT_JSON.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

report = [
    "# CrickPredict - Cricsheet Schema Audit",
    "",
    "## Dataset summary",
    "",
    f"- Matches: {len(files)}",
    f"- Innings: {total_innings}",
    f"- Deliveries: {total_deliveries}",
    f"- Legal deliveries: {total_legal_deliveries}",
    f"- Total runs: {total_runs}",
    f"- Batter runs: {total_batter_runs}",
    f"- Extra runs: {total_extra_runs}",
    f"- Wickets: {total_wickets}",
    f"- Date range: {summary['date_range']['first']} to {summary['date_range']['last']}",
    "",
    "## JSON format versions",
]

for version, count in sorted(versions.items()):
    report.append(f"- {version}: {count} matches")

report.extend([
    "",
    "## Seasons",
])

for season, count in sorted(seasons.items()):
    report.append(f"- {season}: {count} matches")

report.extend([
    "",
    "## Teams",
])

for team, count in sorted(teams.items()):
    report.append(f"- {team}: {count} appearances")

report.extend([
    "",
    "## Match types",
])

for match_type, count in sorted(match_types.items()):
    report.append(f"- {match_type}: {count}")

report.extend([
    "",
    "## Extras",
])

for extra in sorted(extras_keys):
    report.append(f"- {extra}")

report.extend([
    "",
    "## Dismissal types",
])

for kind, count in sorted(wicket_kinds.items()):
    report.append(f"- {kind}: {count}")

report.extend([
    "",
    "## Quality checks",
    "",
    f"- Missing required delivery fields: {sum(missing_delivery_fields.values())}",
    f"- Run total mismatches: {len(run_total_mismatches)}",
    f"- Invalid delivery records: {len(invalid_delivery_records)}",
    f"- Invalid innings teams: {len(invalid_innings_teams)}",
    "",
    "## Delivery fields",
])

for field in sorted(delivery_keys):
    report.append(f"- {field}")

OUTPUT_MD.write_text(
    "\n".join(report) + "\n",
    encoding="utf-8"
)

print("\n========== SCHEMA AUDIT RESULTS ==========")

print("Matches:", len(files))
print("Innings:", total_innings)
print("Deliveries:", total_deliveries)
print("Legal deliveries:", total_legal_deliveries)
print("Total runs:", total_runs)
print("Wickets:", total_wickets)

print("\nJSON format versions:", dict(versions))
print("Seasons:", dict(sorted(seasons.items())))
print("Teams:", len(teams))
print("Match types:", dict(match_types))

print("\nExtras:", sorted(extras_keys))
print("Dismissal types:", dict(wicket_kinds))

print("\n========== QUALITY CHECKS ==========")

print("Missing required fields:", dict(missing_delivery_fields))
print("Run total mismatches:", len(run_total_mismatches))
print("Invalid delivery records:", len(invalid_delivery_records))
print("Invalid innings teams:", len(invalid_innings_teams))

print("\nReports saved:")
print(OUTPUT_JSON)
print(OUTPUT_MD)

print("\nSCHEMA AUDIT COMPLETED")
