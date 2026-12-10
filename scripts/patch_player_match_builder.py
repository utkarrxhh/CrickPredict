from pathlib import Path

path = Path("scripts/build_player_match_stats.py")
source = path.read_text(encoding="utf-8")

old_context = '''            "batting_team", "bowling_team"
        ]'''

new_context = '''            "batting_team", "bowling_team", "bowler_id"
        ]'''

if '"batting_team", "bowling_team", "bowler_id"' not in source:
    if source.count(old_context) != 1:
        raise SystemExit("Could not locate wicket context.")
    source = source.replace(old_context, new_context, 1)

start = source.index("event_summary = (")
end = source.index(
    '\n\nrequire(\n    (event_summary["event_team_variants"] == 1).all(),',
    start
)

new_event_summary = '''event_summary = (
    events.groupby(["match_id", "player_id"])
    .agg(
        event_team=("team", "first"),
        event_team_variants=("team", "nunique"),
        event_count=("source", "size"),
        participated_regular=(
            "super_over", lambda x: (~x).any()
        ),
        participated_super_over=("super_over", "any")
    )
    .reset_index()
)

regular_events = events.loc[~events["super_over"]].copy()

regular_role_summary = (
    regular_events.groupby(["match_id", "player_id"])
    .agg(
        was_striker=(
            "source", lambda x: (x == "striker").any()
        ),
        was_non_striker=(
            "source", lambda x: (x == "non_striker").any()
        ),
        was_bowler=(
            "source", lambda x: (x == "bowler").any()
        ),
        was_dismissed=(
            "source", lambda x: (x == "dismissed").any()
        ),
        was_fielder=(
            "source", lambda x: (x == "fielder").any()
        )
    )
    .reset_index()
)

event_summary = event_summary.merge(
    regular_role_summary,
    on=["match_id", "player_id"],
    how="left",
    validate="one_to_one"
)
'''

source = source[:start] + new_event_summary + source[end:]

start_search = source.index("fielder_records = []")
start = source.index(
    "for row in wctx.itertuples(index=False):",
    start_search
)
end = source.index("\n\n\nif fielder_events:", start)

new_fielder_block = '''for row in wctx.itertuples(index=False):

    ids = json.loads(row.fielder_ids_json or "[]")
    names = json.loads(row.fielder_names_json or "[]")

    require(
        len(ids) == len(names),
        "Fielder ID/name arrays do not match."
    )

    participants = {}

    for player_id, name in zip(ids, names):
        if player_id is not None:
            participants[player_id] = name

    if row.wicket_kind == "caught and bowled":
        require(
            row.bowler_id is not None,
            "Caught-and-bowled dismissal has no bowler ID."
        )
        participants.setdefault(row.bowler_id, None)

    for player_id in participants:

        fielder_events.append({
            "match_id": row.match_id,
            "player_id": player_id,
            "team": row.bowling_team,
            "super_over": bool(row.super_over),
            "source": "fielder"
        })

        catches = int(
            row.wicket_kind in ["caught", "caught and bowled"]
            and (
                row.wicket_kind == "caught"
                or player_id == row.bowler_id
            )
        )

        stumpings = int(
            row.wicket_kind == "stumped"
            and player_id in list(participants)[:1]
        )

        fielder_records.append({
            "match_id": row.match_id,
            "player_id": player_id,
            "catches": catches,
            "stumpings": stumpings,
            "run_out_involvements": int(
                row.wicket_kind == "run out"
            )
        })
'''

source = source[:start] + new_fielder_block + source[end:]

old_flag = '''base["has_batted"] = (
    base["was_striker"]
    | base["was_non_striker"]
    | base["is_out"]
)
'''

if 'base["has_bowled"]' not in source:
    if old_flag not in source:
        raise SystemExit("Could not locate batting flag definition.")

    source = source.replace(
        old_flag,
        old_flag + '\nbase["has_bowled"] = base["was_bowler"].astype(bool)\n',
        1
    )

path.write_text(source, encoding="utf-8")

compile(source, str(path), "exec")

print("Bowler attribution: FIXED")
print("Caught-and-bowled attribution: FIXED")
print("Super Over role separation: FIXED")
print("has_bowled feature: FIXED")
print("Python syntax check: PASSED")
