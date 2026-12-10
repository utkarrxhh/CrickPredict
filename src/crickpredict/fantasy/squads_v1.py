"""Canonical IPL franchises and date-scoped squad sources."""

from dataclasses import dataclass
from datetime import date, datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile

import pandas as pd

FRANCHISES = (
    "Chennai Super Kings", "Mumbai Indians", "Royal Challengers Bengaluru", "Kolkata Knight Riders",
    "Gujarat Titans", "Lucknow Super Giants", "Rajasthan Royals", "Sunrisers Hyderabad",
    "Delhi Capitals", "Punjab Kings",
)
LEGACY_NAMES = {
    "Royal Challengers Bengaluru": ("Royal Challengers Bangalore", "RCB"),
    "Delhi Capitals": ("Delhi Daredevils", "DC", "DD"),
    "Punjab Kings": ("Kings XI Punjab", "PBKS", "KXIP"),
    "Chennai Super Kings": ("CSK",), "Mumbai Indians": ("MI",),
    "Kolkata Knight Riders": ("KKR",), "Gujarat Titans": ("GT",),
    "Lucknow Super Giants": ("LSG",), "Rajasthan Royals": ("RR",),
    "Sunrisers Hyderabad": ("SRH",),
}
ALIAS_TO_FRANCHISE = {
    name.casefold(): franchise
    for franchise in FRANCHISES for name in (franchise, *LEGACY_NAMES[franchise])
}
REFERENCE_FIELDS = (
    "season", "team", "player_id", "player_name", "published_on", "effective_from", "effective_until", "source",
)
SUGGESTION_FIELDS = (
    "player_id", "player_name", "team", "source_kind", "source", "known_on", "source_season", "retrieved_at",
)
MAX_SNAPSHOT_BYTES = 256_000


def canonical_franchise(value):
    key = " ".join(str(value).split()).casefold()
    if key not in ALIAS_TO_FRANCHISE:
        raise ValueError(f"Unsupported IPL franchise: {value}")
    return ALIAS_TO_FRANCHISE[key]


def canonical_pair(first, second):
    pair = canonical_franchise(first), canonical_franchise(second)
    if pair[0] == pair[1]:
        raise ValueError("Choose two different IPL franchises.")
    return pair


def model_franchise_mapping(preprocessor):
    """Choose the current label or its trained historical spelling."""
    encoder = preprocessor.named_transformers_["categorical"]
    indices = list(preprocessor.feature_names_in_)[-3:]
    category = dict(zip(indices, encoder.categories_, strict=True))
    supported = set(category["team"]) & set(category["opponent"])
    return {
        team: next((label for label in (team, *LEGACY_NAMES[team]) if label in supported), team)
        for team in FRANCHISES
    }


@dataclass(frozen=True)
class SquadSnapshot:
    identifier: str
    retrieved_at: str
    rows: pd.DataFrame


def _normalized_reference(frame):
    if set(frame.columns) != set(REFERENCE_FIELDS) or not frame.columns.is_unique or frame.empty:
        raise ValueError("Squad CSV must contain rows and exactly these columns: " + ", ".join(REFERENCE_FIELDS))
    rows = frame[list(REFERENCE_FIELDS)].astype("string").fillna("").apply(lambda column: column.str.strip())
    required = [field for field in REFERENCE_FIELDS if field != "effective_until"]
    if rows[required].eq("").any().any():
        raise ValueError("Squad references need an ID, name, source, publication date, season and effective start.")
    rows["team"] = rows["team"].map(canonical_franchise)
    if not rows["season"].str.fullmatch(r"20\d{2}").all():
        raise ValueError("Squad season must be a four-digit year.")
    for name in ("published_on", "effective_from", "effective_until"):
        supplied = rows[name].ne("")
        if not rows.loc[supplied, name].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
            raise ValueError(f"{name} must use YYYY-MM-DD.")
        pd.to_datetime(rows.loc[supplied, name], format="%Y-%m-%d", errors="raise")
    ends = rows["effective_until"].ne("")
    if rows.loc[ends, "effective_until"].le(rows.loc[ends, "effective_from"]).any():
        raise ValueError("effective_until must be after effective_from and is exclusive.")
    ordered = rows.sort_values(["season", "player_id", "effective_from"]).reset_index(drop=True)
    for _, group in ordered.groupby(["season", "player_id"], sort=False):
        previous_end = group["effective_until"].shift()
        if (previous_end.notna() & (previous_end.eq("") | previous_end.gt(group["effective_from"]))).any():
            raise ValueError("Overlapping squad assignments. Close the earlier assignment before a transfer.")
    return ordered


def _snapshot_id(rows):
    payload = rows.to_json(orient="records", force_ascii=False).encode()
    return "squad_v1_" + sha256(payload).hexdigest()


def read_snapshot_csv(content, *, attested):
    """Validate a source-attributed CSV explicitly checked by its importer."""
    if attested is not True:
        raise ValueError("Confirm that you checked the squad CSV against its listed sources.")
    if not content or len(content) > MAX_SNAPSHOT_BYTES:
        raise ValueError("Upload a UTF-8 squad CSV up to 256 KB.")
    try:
        frame = pd.read_csv(BytesIO(content), dtype="string", keep_default_na=False, encoding="utf-8-sig")
    except (ValueError, UnicodeError) as error:
        raise ValueError("Could not read the squad CSV.") from error
    rows = _normalized_reference(frame)
    return SquadSnapshot(_snapshot_id(rows), datetime.now(timezone.utc).isoformat(), rows)


def save_snapshot(snapshot, directory):
    """Publish an immutable version, deduplicated by normalized content."""
    canonical = _normalized_reference(snapshot.rows)
    if _snapshot_id(canonical) != snapshot.identifier:
        raise ValueError("Squad snapshot identifier does not match its data.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{snapshot.identifier}.json"
    content = {"schema_version": 1, "identifier": snapshot.identifier, "retrieved_at": snapshot.retrieved_at,
               "verification": "user-attested source", "rows": canonical.to_dict("records")}
    with tempfile.TemporaryDirectory(prefix=".snapshot-", dir=directory) as staging:
        prepared = Path(staging) / "reference.json"
        prepared.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")
        try:
            os.link(prepared, path)
        except FileExistsError:
            load_snapshot(path)
    return path


def load_snapshot(path):
    path = Path(path)
    contents = json.loads(path.read_text())
    rows = _normalized_reference(pd.DataFrame(contents["rows"]))
    identifier = _snapshot_id(rows)
    if contents["schema_version"] != 1 or contents["identifier"] != identifier or path.stem != identifier:
        raise ValueError("Squad reference version or fingerprint is invalid.")
    timestamp = datetime.fromisoformat(contents["retrieved_at"])
    if timestamp.tzinfo is None:
        raise ValueError("Squad retrieval timestamp must include a timezone.")
    return SquadSnapshot(identifier, timestamp.isoformat(), rows)


class SquadHistory:
    """Produce suggestions from prior appearances and one optional reference version."""

    def __init__(self, appearances, retrieved_at):
        if not {"player_id", "player_name", "team", "match_date"} <= set(appearances):
            raise ValueError("Squad history is missing appearance metadata.")
        frame = appearances[["player_id", "player_name", "team", "match_date"]].copy()
        frame["known_on"] = pd.to_datetime(frame.pop("match_date"), errors="raise")
        if frame["known_on"].isna().any():
            raise ValueError("Historical appearance dates are missing.")
        frame["team"] = frame["team"].map(
            lambda value: ALIAS_TO_FRANCHISE.get(" ".join(str(value).split()).casefold(), value)
        )
        frame["source_season"] = frame["known_on"].dt.year
        self.appearances = frame
        self.retrieved_at = retrieved_at

    def suggest(self, first, second, season, match_date, reference=None, per_team=24):
        teams = canonical_pair(first, second)
        if type(match_date) is not date or season != match_date.year:
            raise ValueError("Match date must fall within the selected IPL season year.")
        if per_team < 1:
            raise ValueError("Suggestion limit must be positive.")
        prior = self.appearances.loc[self.appearances["known_on"].lt(pd.Timestamp(match_date))].copy()
        most_recent = prior.groupby("player_id")["known_on"].transform("max")
        latest = prior.loc[prior["known_on"].eq(most_recent)].copy()
        latest = latest.loc[latest.groupby("player_id")["team"].transform("nunique").eq(1)]
        latest = latest.sort_values(["known_on", "player_name"], ascending=[False, True]).drop_duplicates("player_id")
        date_text = match_date.isoformat()
        active = pd.DataFrame(columns=SUGGESTION_FIELDS)
        if reference is not None:
            rows = reference.rows
            known = rows.loc[
                rows["season"].eq(str(season)) & rows["published_on"].lt(date_text)
                & rows["effective_from"].le(date_text)
            ]
            latest = latest.loc[~latest["player_id"].isin(known["player_id"])]
            active = known.loc[
                known["team"].isin(teams)
                & (known["effective_until"].eq("") | known["effective_until"].gt(date_text))
            ].assign(source_kind="User-verified reference", retrieved_at=reference.retrieved_at)
            active = active.rename(columns={"published_on": "known_on", "season": "source_season"})
        latest = latest.loc[latest["team"].isin(teams)].assign(
            source_kind="Historical appearance", source="CrickPredict development history",
            retrieved_at=self.retrieved_at,
        )
        latest["known_on"] = latest["known_on"].dt.strftime("%Y-%m-%d")
        newest = latest.groupby("team")["source_season"].transform("max")
        latest = latest.loc[latest["source_season"].ge(newest - 1)]
        # Recency prefers in-season appearances. The previous available season
        # provides a fallback without pulling in long-retired players.
        latest = latest.groupby("team", sort=False).head(per_team)
        latest["source_season"] = latest["source_season"].astype("string")
        return pd.concat([active[list(SUGGESTION_FIELDS)], latest[list(SUGGESTION_FIELDS)]], ignore_index=True)
