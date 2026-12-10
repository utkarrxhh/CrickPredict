import hashlib
import json
import sqlite3

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


BASE = Path(__file__).resolve().parents[1]

SOURCE = BASE / "data/raw/ipl_json"
AUDIT = BASE / "data/interim/cricsheet_schema_audit.json"
RAW_ARCHIVE = BASE / "data/raw/ipl_json.zip"

PROCESSED = BASE / "data/processed"
DOCS = BASE / "docs"

DATABASE = PROCESSED / "crickpredict.sqlite"


def json_text(value):
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():

    print("========== CRICKPREDICT NORMALISATION ==========")

    require(SOURCE.exists(), "Raw IPL directory not found.")
    require(AUDIT.exists(), "Schema audit report not found.")
    require(RAW_ARCHIVE.exists(), "Original ZIP archive not found.")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    expected = json.loads(AUDIT.read_text(encoding="utf-8"))

    files = sorted(SOURCE.rglob("*.json"))

    require(
        len(files) == expected["matches"],
        "Match count differs from the schema audit."
    )

    match_rows = []
    innings_rows = []
    delivery_rows = []
    wicket_rows = []
    roster_rows = []

    player_aliases = {}
    unresolved_people = []

    def resolve_player_id(name, registry, context):

        if name is None:
            return None

        player_id = registry.get(name)

        if player_id is None:
            unresolved_people.append({
                "name": name,
                "context": context
            })

        return player_id

    for match_index, file_path in enumerate(files, start=1):

        with file_path.open(encoding="utf-8") as source:
            match = json.load(source)

        meta = match["meta"]
        info = match["info"]

        match_id = file_path.stem

        teams = info["teams"]

        require(len(teams) == 2, f"Invalid teams: {match_id}")

        people_registry = info["registry"]["people"]
        venue_registry = info["registry"].get("venues", {})

        venue = info.get("venue")
        outcome = info.get("outcome", {})
        toss = info.get("toss", {})
        event = info.get("event", {})

        dates = info["dates"]

        roster = info["players"]

        for team, players in roster.items():

            for name in players:

                player_id = resolve_player_id(
                    name,
                    people_registry,
                    f"roster:{match_id}"
                )

                roster_rows.append({
                    "match_id": match_id,
                    "team": team,
                    "player_id": player_id,
                    "player_name": name
                })

                if player_id:
                    if player_id not in player_aliases:
                        player_aliases[player_id] = Counter()

                    player_aliases[player_id][name] += 1

        outcome_margin = outcome.get("by", {})

        match_rows.append({
            "match_id": match_id,
            "source_file": file_path.name,
            "data_version": meta.get("data_version"),
            "revision": meta.get("revision"),
            "season": str(info.get("season")),
            "match_date": min(dates),
            "dates_json": json_text(dates),
            "match_type": info.get("match_type"),
            "gender": info.get("gender"),
            "team_1": teams[0],
            "team_2": teams[1],
            "venue": venue,
            "venue_id": venue_registry.get(venue),
            "city": info.get("city"),
            "overs_limit": info.get("overs"),
            "balls_per_over": info.get("balls_per_over"),
            "toss_winner": toss.get("winner"),
            "toss_decision": toss.get("decision"),
            "toss_uncontested": toss.get("uncontested", False),
            "winner": outcome.get("winner"),
            "result": outcome.get("result"),
            "outcome_method": outcome.get("method"),
            "win_by_runs": outcome_margin.get("runs"),
            "win_by_wickets": outcome_margin.get("wickets"),
            "eliminator": outcome.get("eliminator"),
            "bowl_out_winner": outcome.get("bowl_out"),
            "event_name": event.get("name"),
            "event_match_number": event.get("match_number"),
            "player_of_match_json": json_text(
                info.get("player_of_match", [])
            ),
            "missing_info_json": json_text(info.get("missing", [])),
            "outcome_json": json_text(outcome)
        })

        for innings_number, innings in enumerate(
            match["innings"], start=1
        ):

            batting_team = innings["team"]

            bowling_team = next(
                (team for team in teams if team != batting_team),
                None
            )

            target = innings.get("target", {})
            penalty = innings.get("penalty_runs", {})

            overs = innings.get("overs", [])

            innings_delivery_count = 0
            innings_legal_count = 0
            innings_runs = 0
            innings_wickets = 0

            delivery_sequence = 0

            for over in overs:

                over_number = over["over"]

                for ball_index, delivery in enumerate(
                    over["deliveries"], start=1
                ):

                    delivery_sequence += 1
                    innings_delivery_count += 1

                    batter = delivery["batter"]
                    bowler = delivery["bowler"]
                    non_striker = delivery["non_striker"]

                    batter_id = resolve_player_id(
                        batter, people_registry, "batter"
                    )

                    bowler_id = resolve_player_id(
                        bowler, people_registry, "bowler"
                    )

                    non_striker_id = resolve_player_id(
                        non_striker, people_registry, "non_striker"
                    )

                    runs = delivery["runs"]
                    extras = delivery.get("extras", {})

                    batter_runs = int(runs["batter"])
                    extra_runs = int(runs["extras"])
                    total_runs = int(runs["total"])

                    wides = int(extras.get("wides", 0) or 0)
                    noballs = int(extras.get("noballs", 0) or 0)
                    byes = int(extras.get("byes", 0) or 0)
                    legbyes = int(extras.get("legbyes", 0) or 0)
                    penalty_extras = int(
                        extras.get("penalty", 0) or 0
                    )

                    legal_delivery = wides == 0 and noballs == 0

                    if legal_delivery:
                        innings_legal_count += 1

                    innings_runs += total_runs

                    non_boundary = bool(
                        runs.get("non_boundary", False)
                    )

                    wickets = delivery.get("wickets", [])

                    delivery_rows.append({
                        "match_id": match_id,
                        "innings_number": innings_number,
                        "batting_team": batting_team,
                        "bowling_team": bowling_team,
                        "delivery_sequence": delivery_sequence,
                        "over_number": over_number,
                        "delivery_in_over_index": ball_index,
                        "actual_delivery": str(
                            delivery["actual_delivery"]
                        ),
                        "batter": batter,
                        "batter_id": batter_id,
                        "bowler": bowler,
                        "bowler_id": bowler_id,
                        "non_striker": non_striker,
                        "non_striker_id": non_striker_id,
                        "batter_runs": batter_runs,
                        "extra_runs": extra_runs,
                        "total_runs": total_runs,
                        "wides": wides,
                        "noballs": noballs,
                        "byes": byes,
                        "legbyes": legbyes,
                        "penalty_extras": penalty_extras,
                        "legal_delivery": legal_delivery,
                        "non_boundary": non_boundary,
                        "is_four_boundary": (
                            batter_runs == 4 and not non_boundary
                        ),
                        "is_six_boundary": (
                            batter_runs == 6 and not non_boundary
                        ),
                        "wicket_count": len(wickets),
                        "extras_json": json_text(extras),
                        "replacements_json": json_text(
                            delivery.get("replacements")
                        ),
                        "review_json": json_text(
                            delivery.get("review")
                        )
                    })

                    for wicket_index, wicket in enumerate(
                        wickets, start=1
                    ):

                        innings_wickets += 1

                        player_out = wicket["player_out"]

                        player_out_id = resolve_player_id(
                            player_out,
                            people_registry,
                            "player_out"
                        )

                        fielder_names = [
                            f["name"]
                            for f in wicket.get("fielders", [])
                            if isinstance(f, dict) and "name" in f
                        ]

                        fielder_ids = [
                            resolve_player_id(
                                name,
                                people_registry,
                                "fielder"
                            )
                            for name in fielder_names
                        ]

                        wicket_rows.append({
                            "match_id": match_id,
                            "innings_number": innings_number,
                            "delivery_sequence": delivery_sequence,
                            "wicket_index": wicket_index,
                            "wicket_kind": wicket["kind"],
                            "player_out": player_out,
                            "player_out_id": player_out_id,
                            "fielder_names_json": json_text(
                                fielder_names
                            ),
                            "fielder_ids_json": json_text(
                                fielder_ids
                            )
                        })

            innings_rows.append({
                "match_id": match_id,
                "innings_number": innings_number,
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "super_over": innings.get("super_over", False),
                "declared": innings.get("declared", False),
                "forfeited": innings.get("forfeited", False),
                "target_runs": target.get("runs"),
                "target_overs": target.get("overs"),
                "penalty_runs_pre": penalty.get("pre", 0),
                "penalty_runs_post": penalty.get("post", 0),
                "absent_hurt_json": json_text(
                    innings.get("absent_hurt", [])
                ),
                "powerplays_json": json_text(
                    innings.get("powerplays", [])
                ),
                "miscounted_overs_json": json_text(
                    innings.get("miscounted_overs", {})
                ),
                "overs_recorded": len(overs),
                "deliveries_recorded": innings_delivery_count,
                "legal_deliveries": innings_legal_count,
                "runs_from_deliveries": innings_runs,
                "wickets_recorded": innings_wickets
            })

        if match_index % 250 == 0:
            print(f"Processed {match_index}/{len(files)} matches")

    if unresolved_people:
        print("\nUnresolved player references:")
        for item in unresolved_people[:20]:
            print(item)

        raise ValueError(
            f"{len(unresolved_people)} player references "
            "could not be mapped to stable registry IDs."
        )

    tables = {
        "matches": pd.DataFrame(match_rows),
        "innings": pd.DataFrame(innings_rows),
        "deliveries": pd.DataFrame(delivery_rows),
        "wickets": pd.DataFrame(wicket_rows),
        "match_roster": pd.DataFrame(roster_rows),
        "players": pd.DataFrame([
            {
                "player_id": player_id,
                "canonical_name": names.most_common(1)[0][0],
                "aliases_json": json_text(sorted(names.keys())),
                "roster_appearances": sum(names.values())
            }
            for player_id, names in player_aliases.items()
        ])
    }

    print("\n========== DATA VALIDATION ==========")

    observed = {
        "matches": len(tables["matches"]),
        "innings": len(tables["innings"]),
        "deliveries": len(tables["deliveries"]),
        "wickets": len(tables["wickets"]),
        "legal_deliveries": int(
            tables["deliveries"]["legal_delivery"].sum()
        ),
        "total_runs": int(
            tables["deliveries"]["total_runs"].sum()
        )
    }

    for key in [
        "matches", "innings", "deliveries",
        "legal_deliveries", "total_runs", "wickets"
    ]:
        require(
            observed[key] == expected[key],
            f"{key} mismatch: observed {observed[key]}, "
            f"expected {expected[key]}"
        )
        print(f"{key}: {observed[key]} - PASSED")

    require(
        tables["matches"]["match_id"].is_unique,
        "Duplicate match IDs found."
    )

    require(
        not tables["deliveries"].duplicated(
            ["match_id", "innings_number", "delivery_sequence"]
        ).any(),
        "Duplicate delivery keys found."
    )

    require(
        not tables["wickets"].duplicated(
            ["match_id", "innings_number",
             "delivery_sequence", "wicket_index"]
        ).any(),
        "Duplicate wicket keys found."
    )

    for field in [
        "batter_id", "bowler_id", "non_striker_id"
    ]:
        require(
            tables["deliveries"][field].notna().all(),
            f"Unresolved IDs in {field}"
        )

    require(
        tables["match_roster"]["player_id"].notna().all(),
        "Unresolved player IDs in match roster."
    )

    require(
        tables["wickets"]["player_out_id"].notna().all(),
        "Unresolved dismissed player IDs."
    )

    print("Unique match IDs: PASSED")
    print("Unique delivery keys: PASSED")
    print("Unique wicket keys: PASSED")
    print("Stable player IDs: PASSED")

    print("\n========== SAVING PARQUET FILES ==========")

    for name, df in tables.items():

        output = PROCESSED / f"{name}.parquet"

        df.to_parquet(output, index=False)

        check = pd.read_parquet(output)

        require(
            len(check) == len(df),
            f"Parquet round-trip failed: {name}"
        )

        print(f"{name}.parquet: {len(df)} rows - PASSED")

    print("\n========== BUILDING SQLITE DATABASE ==========")

    with sqlite3.connect(DATABASE) as connection:

        for name, df in tables.items():

            df.to_sql(
                name,
                connection,
                if_exists="replace",
                index=False,
                chunksize=5000
            )

            result = connection.execute(
                f"SELECT COUNT(*) FROM {name}"
            ).fetchone()[0]

            require(
                result == len(df),
                f"SQLite row count mismatch: {name}"
            )

            print(f"{name} SQLite table: {result} rows - PASSED")

        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        require(integrity == "ok", "SQLite integrity check failed.")

    print("SQLite database integrity: PASSED")

    print("\n========== REPRODUCIBILITY REPORT ==========")

    digest = hashlib.sha256()

    with RAW_ARCHIVE.open("rb") as archive:
        for chunk in iter(lambda: archive.read(1024 * 1024), b""):
            digest.update(chunk)

    quality = {
        "source": "Cricsheet IPL JSON",
        "archive_sha256": digest.hexdigest(),
        "processed_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "observed_counts": observed,
        "table_rows": {
            name: len(df) for name, df in tables.items()
        },
        "unresolved_player_references": 0,
        "validation": "PASSED"
    }

    (PROCESSED / "normalization_quality_report.json").write_text(
        json.dumps(quality, indent=2),
        encoding="utf-8"
    )

    dictionary = [
        "# CrickPredict Normalized Data Dictionary",
        "",
        "Source: Cricsheet IPL JSON",
        "",
        "The original raw files remain unchanged.",
        ""
    ]

    for name, df in tables.items():
        dictionary.extend([
            f"## {name}",
            "",
            f"Rows: {len(df)}",
            "",
            "Columns:",
            ""
        ])

        dictionary.extend(
            f"- `{column}`"
            for column in df.columns
        )

        dictionary.append("")

    (DOCS / "normalized_data_dictionary.md").write_text(
        "\n".join(dictionary),
        encoding="utf-8"
    )

    status_path = BASE / "PROJECT_STATUS.md"
    status = status_path.read_text(encoding="utf-8")

    section = (
        "\n## Phase 2: Data cleaning and preprocessing\n\n"
        "- [x] Cricsheet schema audit completed\n"
        "- [x] Canonical datasets generated and validated\n"
    )

    marker = "## Phase 2: Data cleaning and preprocessing"

    if marker not in status:
        status += section

    status_path.write_text(status, encoding="utf-8")

    print("\n========== NORMALISATION SUCCESSFUL ==========")
    print("Parquet datasets: 6")
    print("SQLite database:", DATABASE)
    print("Data dictionary:", DOCS / "normalized_data_dictionary.md")
    print("Quality report: data/processed/normalization_quality_report.json")
    print("Original JSON files: UNCHANGED")


if __name__ == "__main__":
    main()
