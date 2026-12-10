import json
import sqlite3

from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DB = BASE / "data/processed/crickpredict.sqlite"
REPORT = BASE / "data/processed/relational_integrity_report.json"
QUALITY = BASE / "data/processed/normalization_quality_report.json"

print("========== RELATIONAL INTEGRITY AUDIT ==========")

if not DB.exists():
    raise FileNotFoundError("SQLite database not found.")

expected = json.loads(QUALITY.read_text(encoding="utf-8"))
expected_rows = expected["table_rows"]

conn = sqlite3.connect(DB)
conn.row_factory = sqlite3.Row

def scalar(query):
    return conn.execute(query).fetchone()[0]

checks = {}

def check(name, passed, details=None):
    checks[name] = {
        "passed": bool(passed),
        "details": details
    }
    status = "PASSED" if passed else "FAILED"
    print(f"{name}: {status}")
    if details is not None and not passed:
        print("  Details:", details)


tables = [
    "matches", "innings", "deliveries",
    "wickets", "match_roster", "players"
]

print("\n1. TABLE COUNTS")

actual_rows = {}

for table in tables:
    count = scalar(f"SELECT COUNT(*) FROM {table}")
    actual_rows[table] = count

    check(
        f"{table} row count",
        count == expected_rows[table],
        {"actual": count, "expected": expected_rows[table]}
    )


print("\n2. PRIMARY KEY DUPLICATES")

duplicate_queries = {
    "matches": """
        SELECT COUNT(*) FROM (
            SELECT match_id FROM matches
            GROUP BY match_id HAVING COUNT(*) > 1
        )
    """,
    "players": """
        SELECT COUNT(*) FROM (
            SELECT player_id FROM players
            GROUP BY player_id HAVING COUNT(*) > 1
        )
    """,
    "innings": """
        SELECT COUNT(*) FROM (
            SELECT match_id, innings_number
            FROM innings
            GROUP BY match_id, innings_number
            HAVING COUNT(*) > 1
        )
    """,
    "deliveries": """
        SELECT COUNT(*) FROM (
            SELECT match_id, innings_number, delivery_sequence
            FROM deliveries
            GROUP BY match_id, innings_number, delivery_sequence
            HAVING COUNT(*) > 1
        )
    """,
    "wickets": """
        SELECT COUNT(*) FROM (
            SELECT match_id, innings_number,
                   delivery_sequence, wicket_index
            FROM wickets
            GROUP BY match_id, innings_number,
                     delivery_sequence, wicket_index
            HAVING COUNT(*) > 1
        )
    """,
    "match_roster": """
        SELECT COUNT(*) FROM (
            SELECT match_id, player_id
            FROM match_roster
            GROUP BY match_id, player_id
            HAVING COUNT(*) > 1
        )
    """
}

for table, query in duplicate_queries.items():
    count = scalar(query)
    check(f"{table} duplicate keys", count == 0, count)


print("\n3. FOREIGN KEY RELATIONSHIPS")

orphan_queries = {
    "innings -> matches": """
        SELECT COUNT(*) FROM innings i
        LEFT JOIN matches m ON i.match_id = m.match_id
        WHERE m.match_id IS NULL
    """,
    "deliveries -> innings": """
        SELECT COUNT(*) FROM deliveries d
        LEFT JOIN innings i
        ON d.match_id = i.match_id
        AND d.innings_number = i.innings_number
        WHERE i.match_id IS NULL
    """,
    "wickets -> deliveries": """
        SELECT COUNT(*) FROM wickets w
        LEFT JOIN deliveries d
        ON w.match_id = d.match_id
        AND w.innings_number = d.innings_number
        AND w.delivery_sequence = d.delivery_sequence
        WHERE d.match_id IS NULL
    """,
    "roster -> matches": """
        SELECT COUNT(*) FROM match_roster r
        LEFT JOIN matches m ON r.match_id = m.match_id
        WHERE m.match_id IS NULL
    """
}

for relationship, query in orphan_queries.items():
    count = scalar(query)
    check(relationship, count == 0, count)


print("\n4. PLAYER ID RELATIONSHIPS")

player_queries = {
    "roster player IDs": """
        SELECT COUNT(*) FROM match_roster r
        LEFT JOIN players p ON r.player_id = p.player_id
        WHERE p.player_id IS NULL OR r.player_id IS NULL
    """,
    "batter IDs": """
        SELECT COUNT(*) FROM deliveries d
        LEFT JOIN players p ON d.batter_id = p.player_id
        WHERE p.player_id IS NULL
    """,
    "bowler IDs": """
        SELECT COUNT(*) FROM deliveries d
        LEFT JOIN players p ON d.bowler_id = p.player_id
        WHERE p.player_id IS NULL
    """,
    "non-striker IDs": """
        SELECT COUNT(*) FROM deliveries d
        LEFT JOIN players p ON d.non_striker_id = p.player_id
        WHERE p.player_id IS NULL
    """,
    "dismissed player IDs": """
        SELECT COUNT(*) FROM wickets w
        LEFT JOIN players p ON w.player_out_id = p.player_id
        WHERE p.player_id IS NULL
    """
}

for relationship, query in player_queries.items():
    count = scalar(query)
    check(relationship, count == 0, count)


print("\n5. TEAM RELATIONSHIPS")

invalid_team_queries = {
    "match teams": """
        SELECT COUNT(*) FROM matches
        WHERE team_1 IS NULL
        OR team_2 IS NULL
        OR team_1 = team_2
    """,
    "toss winners": """
        SELECT COUNT(*) FROM matches
        WHERE toss_winner IS NOT NULL
        AND toss_winner NOT IN (team_1, team_2)
    """,
    "match winners": """
        SELECT COUNT(*) FROM matches
        WHERE winner IS NOT NULL
        AND winner NOT IN (team_1, team_2)
    """,
    "innings teams": """
        SELECT COUNT(*) FROM innings i
        JOIN matches m ON i.match_id = m.match_id
        WHERE i.batting_team NOT IN (m.team_1, m.team_2)
        OR i.bowling_team NOT IN (m.team_1, m.team_2)
        OR i.batting_team = i.bowling_team
    """,
    "roster teams": """
        SELECT COUNT(*) FROM match_roster r
        JOIN matches m ON r.match_id = m.match_id
        WHERE r.team NOT IN (m.team_1, m.team_2)
    """,
    "delivery teams": """
        SELECT COUNT(*) FROM deliveries d
        JOIN innings i
        ON d.match_id = i.match_id
        AND d.innings_number = i.innings_number
        WHERE d.batting_team <> i.batting_team
        OR d.bowling_team <> i.bowling_team
    """
}

for relationship, query in invalid_team_queries.items():
    count = scalar(query)
    check(relationship, count == 0, count)


print("\n6. INNINGS RECONCILIATION")

reconciliation_query = """
SELECT
    i.match_id,
    i.innings_number,
    i.runs_from_deliveries,
    i.deliveries_recorded,
    i.legal_deliveries,
    i.wickets_recorded,
    COALESCE(SUM(d.total_runs), 0) AS actual_runs,
    COUNT(d.match_id) AS actual_deliveries,
    COALESCE(SUM(d.legal_delivery), 0) AS actual_legal,
    COALESCE(SUM(d.wicket_count), 0) AS actual_wickets
FROM innings i
LEFT JOIN deliveries d
ON i.match_id = d.match_id
AND i.innings_number = d.innings_number
GROUP BY i.match_id, i.innings_number
"""

reconciliation_errors = []

for row in conn.execute(reconciliation_query):
    row = dict(row)

    pairs = [
        ("runs_from_deliveries", "actual_runs"),
        ("deliveries_recorded", "actual_deliveries"),
        ("legal_deliveries", "actual_legal"),
        ("wickets_recorded", "actual_wickets")
    ]

    for expected_field, actual_field in pairs:
        if row[expected_field] != row[actual_field]:
            reconciliation_errors.append({
                "match_id": row["match_id"],
                "innings_number": row["innings_number"],
                "field": expected_field,
                "expected": row[expected_field],
                "actual": row[actual_field]
            })

check(
    "Innings statistical reconciliation",
    len(reconciliation_errors) == 0,
    reconciliation_errors[:10]
)


print("\n7. DELIVERY-LEVEL CONSISTENCY")

checks_sql = {
    "run arithmetic": """
        SELECT COUNT(*) FROM deliveries
        WHERE total_runs <> batter_runs + extra_runs
    """,
    "legal delivery flags": """
        SELECT COUNT(*) FROM deliveries
        WHERE legal_delivery <>
        CASE WHEN wides = 0 AND noballs = 0
        THEN 1 ELSE 0 END
    """,
    "wicket counts": """
        SELECT COUNT(*) FROM (
            SELECT
                d.match_id,
                d.innings_number,
                d.delivery_sequence,
                d.wicket_count,
                COUNT(w.match_id) AS actual_wickets
            FROM deliveries d
            LEFT JOIN wickets w
            ON d.match_id = w.match_id
            AND d.innings_number = w.innings_number
            AND d.delivery_sequence = w.delivery_sequence
            GROUP BY
                d.match_id,
                d.innings_number,
                d.delivery_sequence
            HAVING d.wicket_count <> actual_wickets
        )
    """
}

for name, query in checks_sql.items():
    count = scalar(query)
    check(name, count == 0, count)


print("\n8. DATABASE INTEGRITY")

integrity = scalar("PRAGMA integrity_check")
check("SQLite integrity", integrity == "ok", integrity)

conn.close()


failed = [
    name for name, result in checks.items()
    if not result["passed"]
]

report = {
    "status": "PASSED" if not failed else "FAILED",
    "total_checks": len(checks),
    "passed_checks": len(checks) - len(failed),
    "failed_checks": failed,
    "table_rows": actual_rows,
    "checks": checks
}

REPORT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL RESULT ==========")
print("Total checks:", len(checks))
print("Passed:", len(checks) - len(failed))
print("Failed:", len(failed))

if failed:
    print("Failed checks:", failed)
    raise SystemExit("RELATIONAL AUDIT FAILED")

status_path = BASE / "PROJECT_STATUS.md"
status = status_path.read_text(encoding="utf-8")

milestone = "- [x] Relational integrity verified"

if milestone not in status:
    status += "\n" + milestone + "\n"
    status_path.write_text(status, encoding="utf-8")

print("Relational integrity: PASSED")
print("Report saved:", REPORT)
print("PROJECT STATUS UPDATED")

print("\nALL RELATIONAL INTEGRITY TESTS PASSED")
