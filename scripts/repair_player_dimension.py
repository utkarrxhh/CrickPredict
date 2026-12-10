import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data/processed"

print("========== PLAYER DIMENSION REPAIR ==========")

player_file = DATA / "players.parquet"
database = DATA / "crickpredict.sqlite"

players = pd.read_parquet(player_file)
deliveries = pd.read_parquet(DATA / "deliveries.parquet")
wickets = pd.read_parquet(DATA / "wickets.parquet")

if not (DATA / "players_roster_only.parquet").exists():
    players.to_parquet(
        DATA / "players_roster_only.parquet",
        index=False
    )

known = set(players["player_id"])

observations = defaultdict(lambda: {
    "names": Counter(),
    "roles": Counter()
})

def add(player_id, name, role):
    if player_id is None or pd.isna(player_id):
        return
    if not isinstance(name, str) or not name.strip():
        return

    observations[player_id]["names"][name] += 1
    observations[player_id]["roles"][role] += 1

for row in deliveries.itertuples(index=False):
    add(row.batter_id, row.batter, "batter")
    add(row.bowler_id, row.bowler, "bowler")
    add(row.non_striker_id, row.non_striker, "non_striker")

for row in wickets.itertuples(index=False):
    add(row.player_out_id, row.player_out, "dismissed")

    names = json.loads(row.fielder_names_json or "[]")
    ids = json.loads(row.fielder_ids_json or "[]")

    if len(names) != len(ids):
        raise ValueError("Fielder names and IDs do not match.")

    for player_id, name in zip(ids, names):
        add(player_id, name, "fielder")

missing = set(observations) - known

if len(missing) not in (0, 7):
    raise ValueError(
        f"Unexpected missing ID count: {len(missing)}"
    )

new_rows = []

for player_id in sorted(missing):
    item = observations[player_id]
    name = item["names"].most_common(1)[0][0]

    new_rows.append({
        "player_id": player_id,
        "canonical_name": name,
        "aliases_json": json.dumps(
            sorted(item["names"].keys()),
            ensure_ascii=False
        ),
        "roster_appearances": 0
    })

    print("Adding participant:", name, player_id)
    print("Observed roles:", dict(item["roles"]))

expanded = pd.concat(
    [players, pd.DataFrame(new_rows)],
    ignore_index=True
) if new_rows else players.copy()

if expanded["player_id"].duplicated().any():
    raise ValueError("Duplicate player IDs detected.")

expanded.to_parquet(
    DATA / "players.expanded.tmp.parquet",
    index=False
)

check = pd.read_parquet(DATA / "players.expanded.tmp.parquet")

if len(check) != len(expanded):
    raise ValueError("Parquet verification failed.")

(DATA / "players.expanded.tmp.parquet").replace(player_file)

with sqlite3.connect(database) as conn:
    expanded.to_sql(
        "players",
        conn,
        if_exists="replace",
        index=False
    )

    count = conn.execute(
        "SELECT COUNT(*) FROM players"
    ).fetchone()[0]

    integrity = conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    if count != len(expanded) or integrity != "ok":
        raise ValueError("SQLite player dimension verification failed.")

quality_file = DATA / "normalization_quality_report.json"

if quality_file.exists():
    quality = json.loads(quality_file.read_text())
    quality["table_rows"]["players"] = len(expanded)
    quality["player_dimension_basis"] = (
        "Roster-listed players plus all recorded cricket participants"
    )
    quality["original_roster_player_count"] = len(players)

    quality_file.write_text(json.dumps(quality, indent=2))

report = {
    "original_players": len(players),
    "new_players": len(new_rows),
    "expanded_players": len(expanded),
    "new_player_ids": sorted(missing),
    "status": "PASSED"
}

(DATA / "player_dimension_repair_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\nOriginal player records:", len(players))
print("New participant records:", len(new_rows))
print("Expanded player records:", len(expanded))
print("Parquet verification: PASSED")
print("SQLite verification: PASSED")
print("PLAYER DIMENSION REPAIR SUCCESSFUL")
