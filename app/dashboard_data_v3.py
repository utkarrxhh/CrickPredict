"""IPL-wide input adapter for the frozen fantasy predictor and optimizer."""

from dataclasses import replace
from datetime import datetime, timezone

import pandas as pd

from app.dashboard_data_v1 import (
    ROOT, CANDIDATE_FIELDS, MatchContext, MatchInput, empty_candidates, read_candidate_csv,
    read_development, score_match, validate_inputs,
)
from crickpredict.fantasy.squads_v1 import (
    SquadHistory, canonical_franchise, canonical_pair, model_franchise_mapping,
)

PILOT_ID = "1426263"
PILOT_FILE = ROOT / "tests" / "fixtures" / "dashboard_ipl_pilot_v3.csv"
REFERENCES = ROOT / "data" / "reference" / "ipl_squads_v1"
FIXTURE_FIELDS = ("match_date", "team_one", "team_two", "venue", "source", "toss_winner", "toss_decision")


def load_squad_history(data=None):
    frame = read_development("player_match_stats", [
        "player_id", "player_name", "team", "match_date", "roster_listed", "participated_regular",
    ], data=data)
    used = frame.loc[frame["roster_listed"] | frame["participated_regular"]]
    return SquadHistory(used, datetime.now(timezone.utc).isoformat())


def match_context(match_date, team_one, team_two, venue, toss_winner="", toss_decision=""):
    first, second = canonical_pair(team_one, team_two)
    toss = canonical_franchise(toss_winner) if toss_winner else ""
    return MatchContext(match_date, first, second, venue, toss, toss_decision)


def candidate_match(context, draft, registry, *, source="IPL Match Centre", kind="manual", assumptions=""):
    normalized = draft.copy()
    if "team" in normalized:
        if normalized["team"].astype("string").fillna("").str.strip().eq("").any():
            raise ValueError("Assign a competing franchise to every candidate.")
        normalized["team"] = normalized["team"].map(canonical_franchise)
    validated = validate_inputs(context, normalized, registry)
    return MatchInput(context, validated, source, kind, datetime.now(timezone.utc), assumptions)


def read_fixture_csv(content):
    """Read a user-supplied fixture schedule with optional toss context."""
    frame = read_candidate_csv(content)
    if not set(FIXTURE_FIELDS[:5]) <= set(frame) or set(frame) - set(FIXTURE_FIELDS) or not 1 <= len(frame) <= 100:
        raise ValueError("Fixture CSV needs 1–100 rows and the columns in the schedule template.")
    rows = frame.reindex(columns=FIXTURE_FIELDS).fillna("")
    fixtures = []
    seen = set()
    for row in rows.itertuples(index=False):
        date_text = row.match_date.strip()
        match_date = datetime.strptime(date_text, "%Y-%m-%d").date()
        if match_date.isoformat() != date_text or not row.source.strip():
            raise ValueError("Every fixture needs a YYYY-MM-DD match date and a source.")
        match = match_context(match_date, row.team_one, row.team_two, row.venue.strip(),
                              row.toss_winner.strip(), row.toss_decision.strip().capitalize())
        key = (match_date, frozenset((match.team_one, match.team_two)), match.venue)
        if key in seen:
            raise ValueError("Fixture CSV contains a duplicate match.")
        seen.add(key)
        fixtures.append((match, row.source.strip()))
    return fixtures


def score_ipl_match(predictor, match):
    """Use frozen category spellings without displaying historical aliases as current names."""
    mapping = model_franchise_mapping(predictor.preprocessor)
    pool = match.candidates.copy()
    for column in ("team", "opponent"):
        pool[column] = pool[column].map(mapping)
    scored = score_match(predictor, replace(match, candidates=pool))
    identity = match.candidates.set_index("player_id")
    for column in ("team", "opponent"):
        scored[column] = scored["player_id"].map(identity[column])
    return scored


def add_suggestions(draft, suggestions):
    selected = suggestions[["player_id", "player_name", "team"]].copy()
    existing = draft.loc[draft["player_id"].notna(), ["player_id", "team"]]
    collisions = selected.merge(existing, on="player_id", suffixes=("", "_existing"))
    if collisions["team_existing"].notna().any() and (
        collisions["team_existing"].notna() & collisions["team_existing"].ne(collisions["team"])
    ).any():
        raise ValueError("A suggested player already has a different team in your draft. Review that assignment first.")
    additions = selected.loc[~selected["player_id"].isin(existing["player_id"])].copy()
    additions["availability_status"] = "unconfirmed"
    additions["locked"] = False
    additions["excluded"] = False
    return pd.concat([draft, additions.reindex(columns=CANDIDATE_FIELDS)], ignore_index=True)


def apply_availability(draft, confirmed, substitutes):
    confirmed, substitutes = set(confirmed), set(substitutes)
    if confirmed & substitutes:
        raise ValueError("A player cannot be both confirmed XI and nominated substitute.")
    changed = draft.copy()
    if not (confirmed | substitutes) <= set(changed["player_id"]):
        raise ValueError("Availability selection contains a player outside the candidate pool.")
    prior = changed["availability_status"].fillna("unconfirmed")
    updated = prior.mask(prior.isin(["confirmed_starting_xi", "nominated_substitute"]), "unconfirmed")
    updated = updated.mask(changed["player_id"].isin(confirmed), "confirmed_starting_xi")
    updated = updated.mask(changed["player_id"].isin(substitutes), "nominated_substitute")
    retained = prior.isin(["nominated_substitute", "unconfirmed"]) & updated.isin(["nominated_substitute", "unconfirmed"])
    changed["availability_status"] = updated
    changed["activation_probability"] = changed["activation_probability"].where(retained)
    return changed


def other_franchise_pilot(data=None):
    meta = read_development("matches", ["match_date", "team_1", "team_2", "venue"], data=data, match_ids=[PILOT_ID]).iloc[0]
    context = match_context(
        pd.Timestamp(meta["match_date"]).date(), meta["team_1"], meta["team_2"], meta["venue"],
    )
    draft = read_candidate_csv(PILOT_FILE.read_bytes())
    draft["team"] = draft["team"].map(canonical_franchise)
    appeared = read_development("player_match_stats", ["player_id", "team"], data=data, match_ids=[PILOT_ID])
    appeared["team"] = appeared["team"].map(canonical_franchise)
    if not set(zip(draft["player_id"], draft["team"])) <= set(zip(appeared["player_id"], appeared["team"])):
        raise ValueError("Illustrative pilot contains a player outside the historical match.")
    return context, draft if len(draft) else empty_candidates()
