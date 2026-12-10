"""Offline providers and adapters for the local CrickPredict dashboard."""

from dataclasses import dataclass
from datetime import date, datetime, timezone
from io import BytesIO
import json
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from crickpredict.fantasy.intelligence import STATUSES, FantasyPredictor, candidate_availability
from crickpredict.fantasy.lineup import FantasyLineupPlanner
from crickpredict.fantasy.optimizer import ROLES, ContestRules, FantasyXIOptimizer
from crickpredict.features.advanced import AdvancedFeatureEngine
from crickpredict.features.inference import HISTORY_COLUMNS, InferenceFeatureEngine, METADATA
from crickpredict.features.role_history import DELIVERY_COLUMNS, INNINGS_COLUMNS, STATS_COLUMNS, RoleHistoryBuilder

from app.runtime_paths import runtime_root

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
PILOT_ID = "1426297"
FIRST_PREDICTION_DATE = date(2024, 1, 1)
CANDIDATE_FIELDS = ("player_id", "player_name", "team", "fantasy_role", "credits",
                    "availability_status", "activation_probability", "locked", "excluded")
REQUIRED = {"player_id", "team", "fantasy_role", "credits", "availability_status"}
MAX_CANDIDATES = 100
MAX_CSV_BYTES = 128_000
FORM_COLUMNS = ["player_id", "player_name", "match_date", "team", "opponent",
                "batting_runs", "wickets_credited", "legal_balls_bowled", "catches",
                "roster_listed", "participated_regular"]


@dataclass(frozen=True)
class MatchContext:
    match_date: date
    team_one: str
    team_two: str
    venue: str
    toss_winner: str = ""
    toss_decision: str = ""

    def __post_init__(self):
        fields = (self.team_one, self.team_two, self.venue, self.toss_winner, self.toss_decision)
        if type(self.match_date) is not date or not all(isinstance(value, str) for value in fields):
            raise ValueError("Provide a calendar date, franchises and venue.")
        if self.match_date < FIRST_PREDICTION_DATE:
            raise ValueError("Choose a date from 2024 onward, after the model's selection and calibration season.")
        if not all(value.strip() == value and value for value in fields[:3]):
            raise ValueError("Provide both franchises and a venue without surrounding whitespace.")
        if self.team_one == self.team_two:
            raise ValueError("Choose two different franchises.")
        if self.toss_winner and self.toss_winner not in (self.team_one, self.team_two):
            raise ValueError("The toss winner must be a competing franchise.")
        if self.toss_decision not in ("", "Bat", "Field") or (self.toss_decision and not self.toss_winner):
            raise ValueError("A toss decision needs a toss winner and must be Bat or Field.")


@dataclass(frozen=True)
class MatchInput:
    context: MatchContext
    candidates: pd.DataFrame
    source: str
    source_kind: str
    received_at: datetime
    assumptions: str = ""


class DataProvider(Protocol):
    """A provider returns one validated candidate pool and its provenance."""

    def load(self, context: MatchContext, payload, registry: dict[str, str]) -> MatchInput: ...


def empty_candidates():
    return pd.DataFrame(columns=CANDIDATE_FIELDS)


def _flag(values, name):
    labels = values.astype("string").str.strip().str.lower().fillna("")
    if not labels.isin(["", "true", "false", "1", "0"]).all():
        raise ValueError(f"{name} must be true or false.")
    return labels.isin(["true", "1"])


def validate_inputs(context, candidates, registry):
    if not candidates.columns.is_unique or not REQUIRED <= set(candidates):
        raise ValueError("Candidate columns required: " + ", ".join(sorted(REQUIRED)))
    if not len(candidates) or len(candidates) > MAX_CANDIDATES:
        raise ValueError(f"Provide between 1 and {MAX_CANDIDATES} candidates.")
    unexpected = set(candidates) - set(CANDIDATE_FIELDS)
    if unexpected:
        raise ValueError("Unexpected candidate columns: " + ", ".join(sorted(unexpected)))
    frame = candidates.reindex(columns=CANDIDATE_FIELDS).copy().reset_index(drop=True)
    for column in ("player_id", "player_name", "team", "fantasy_role", "availability_status"):
        frame[column] = frame[column].astype("string").fillna("").str.strip()
    if frame["player_id"].eq("").any() or frame["player_id"].duplicated().any():
        raise ValueError("Every candidate must have a unique player ID.")
    canonical = frame["player_id"].map(registry).astype("string")
    frame["player_name"] = canonical.fillna(frame["player_name"])
    if frame["player_name"].eq("").any():
        raise ValueError("Supply a name for each candidate outside the local registry.")
    if not frame["team"].isin([context.team_one, context.team_two]).all():
        raise ValueError("Every candidate team must be a competing franchise.")
    if not frame["fantasy_role"].isin(ROLES).all():
        raise ValueError("Supply an official fantasy role (WK, BAT, AR or BOWL) for each candidate.")
    if not frame["availability_status"].isin(STATUSES).all():
        raise ValueError("Supply a valid availability status for every candidate.")
    for column in ("credits", "activation_probability"):
        if any(isinstance(value, (bool, np.bool_)) for value in frame[column]):
            raise ValueError(f"{column} must be numeric.")
        cleaned = frame[column].astype("string").str.strip().replace("", pd.NA)
        frame[column] = pd.to_numeric(cleaned, errors="raise").astype(float)
    if not (np.isfinite(frame["credits"]) & frame["credits"].gt(0)).all():
        raise ValueError("Every candidate must have a positive finite credit cost.")
    for flag in ("locked", "excluded"):
        frame[flag] = _flag(frame[flag], flag)
    if (frame["locked"] & (frame["excluded"] | frame["availability_status"].eq("unavailable"))).any():
        raise ValueError("A mandatory player cannot be excluded or unavailable.")
    frame["match_id"] = f"dashboard:{context.match_date}:{context.team_one}:{context.team_two}"
    frame["match_date"] = pd.Timestamp(context.match_date)
    frame["season"] = str(context.match_date.year)
    frame["venue"] = context.venue
    frame["opponent"] = frame["team"].map({context.team_one: context.team_two,
                                          context.team_two: context.team_one})
    checked = candidate_availability(frame)
    frame["activation_probability"] = checked["activation_probability"]
    return frame


class ManualProvider:
    def load(self, context, payload, registry):
        return MatchInput(context, validate_inputs(context, payload, registry), "Manual entry", "manual",
                          datetime.now(timezone.utc))


class CSVProvider:
    def load(self, context, payload, registry):
        frame = read_candidate_csv(payload)
        return MatchInput(context, validate_inputs(context, frame, registry), "Uploaded candidate CSV", "csv",
                          datetime.now(timezone.utc))


def read_candidate_csv(content):
    if not content or len(content) > MAX_CSV_BYTES:
        raise ValueError("Upload a UTF-8 CSV between 1 byte and 128 KB.")
    try:
        return pd.read_csv(BytesIO(content), dtype="string", keep_default_na=False,
                           encoding="utf-8-sig", nrows=MAX_CANDIDATES + 1)
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError("Could not read the candidate CSV. Use a UTF-8 file with column headers.") from error


def export_csv(frame):
    """Export UTF-8 data while keeping spreadsheet formula-like text inert."""
    safe = frame.copy()
    for name in safe.select_dtypes(include=["object", "string"]).columns:
        safe[name] = safe[name].map(
            lambda value: "'" + value
            if isinstance(value, str) and (value.startswith(("\t", "\r", "\n"))
                                           or value.lstrip().startswith(("=", "+", "-", "@")))
            else value
        )
    return safe.to_csv(index=False).encode("utf-8")


def runtime_data():
    root = runtime_root.get()
    return root / "data" / "processed" if root is not None else DATA


def runtime_artifacts():
    root = runtime_root.get()
    return root / "artifacts" if root is not None else ARTIFACTS


def development_ids(data=None):
    if data is None:
        data = runtime_data()
    split = pd.read_parquet(data / "match_temporal_split.parquet", columns=["match_id", "split"])
    return sorted(split.loc[split["split"].isin(["train", "validation"]), "match_id"].astype(str).unique())


def read_development(name, columns, data=None, match_ids=None):
    if data is None:
        data = runtime_data()
    allowed = development_ids(data)
    ids = allowed if match_ids is None else sorted(set(match_ids))
    if not ids or not set(ids) <= set(allowed):
        raise ValueError("Requested history is outside train and validation scope.")
    frame = pd.read_parquet(data / f"{name}.parquet", columns=list(dict.fromkeys(["match_id", *columns])),
                            filters=[("match_id", "in", ids)])
    if not set(frame["match_id"].astype(str)) <= set(ids):
        raise ValueError("Historical source returned out-of-scope matches.")
    return frame


def load_catalog(data=None):
    if data is None:
        data = runtime_data()
    players = pd.read_parquet(data / "players.parquet", columns=["player_id", "canonical_name"])
    matches = read_development("matches", ["team_1", "team_2", "venue"], data=data)
    registry = dict(zip(players["player_id"].astype(str), players["canonical_name"].astype(str)))
    teams = sorted(set(matches["team_1"].dropna()) | set(matches["team_2"].dropna()))
    return registry, teams, sorted(set(matches["venue"].dropna()))


def load_predictor(data=None, artifacts=None):
    if data is None:
        data = runtime_data()
    if artifacts is None:
        artifacts = runtime_artifacts()
    history = read_development("player_match_stats", [*HISTORY_COLUMNS, *STATS_COLUMNS], data=data)
    innings = read_development("innings", INNINGS_COLUMNS, data=data)
    deliveries = read_development("deliveries", DELIVERY_COLUMNS, data=data)
    role_history = RoleHistoryBuilder(development_ids(data)).build(deliveries, innings, history)
    schema = json.loads((data / "final_feature_schema.json").read_text())
    return FantasyPredictor(artifacts / "fantasy_v1", InferenceFeatureEngine(history, schema),
                            AdvancedFeatureEngine(role_history))


def load_player_form(data=None):
    if data is None:
        data = runtime_data()
    frame = read_development("player_match_stats", FORM_COLUMNS, data=data)
    frame["match_date"] = pd.to_datetime(frame["match_date"])
    return frame.loc[frame["roster_listed"] | frame["participated_regular"]].sort_values("match_date")


class PilotProvider:
    """Historical match context and identities with explicitly hypothetical contest inputs."""

    def load(self, context, payload, registry):
        if context is not None or payload is not None:
            raise ValueError("The pilot uses its own historical context and hypothetical inputs.")
        pilot = read_development("player_match_stats", METADATA, match_ids=[PILOT_ID])
        teams = sorted(pilot["team"].unique())
        fixture_path = ROOT / "tests" / "fixtures" / "optimizer_synthetic_pool_v1.json"
        fixture = json.loads(fixture_path.read_text())
        examples = pd.DataFrame(fixture["rows"], columns=fixture["columns"])
        drafts = []
        for team, synthetic_team in zip(teams, ("Amber", "Cobalt")):
            players = pilot.loc[pilot["team"].eq(team)].sort_values("player_id").head(11).reset_index(drop=True)
            draft = examples.loc[examples["team"].eq(synthetic_team)].reset_index(drop=True).copy()
            if len(players) != len(draft):
                raise ValueError("Pilot roster or synthetic fixture size changed.")
            draft["player_id"] = players["player_id"]
            draft["player_name"] = players["player_name"]
            draft["team"] = team
            drafts.append(draft[list(CANDIDATE_FIELDS)])
        first = pilot.iloc[0]
        match = MatchContext(pd.Timestamp(first["match_date"]).date(), *teams, first["venue"])
        assumptions = (
            f"Historical context and player identities from {match.match_date:%d %b %Y}. The 22-player subset, "
            "roles, credits, availability, probabilities, locks and exclusions are hypothetical. "
            "The app generates fresh predictions using observations before the pilot date."
        )
        return MatchInput(match, validate_inputs(match, pd.concat(drafts), registry),
                          "Historical pilot with hypothetical contest inputs", "historical_pilot",
                          datetime.now(timezone.utc), assumptions)


def example_candidates(registry):
    pilot = PilotProvider().load(None, None, registry)
    return pilot.context, export_csv(pilot.candidates[list(CANDIDATE_FIELDS)])


def score_match(predictor, match):
    return FantasyLineupPlanner(predictor, FantasyXIOptimizer()).predict_candidates(match.candidates)


def optimize_match(predictions, rules, **options):
    return FantasyXIOptimizer(rules).optimize(predictions, **options)


def illustrative_rules():
    return ContestRules(**json.loads((ROOT / "configs" / "optimizer_example_v1.json").read_text()))


def read_reports(artifacts=None):
    if artifacts is None:
        artifacts = runtime_artifacts()
    fantasy = artifacts / "fantasy_v1"
    return (
        json.loads((artifacts / "v2_experiments" / "evaluation.json").read_text()),
        json.loads((fantasy / "evaluation.json").read_text()),
        json.loads((fantasy / "manifest.json").read_text()),
    )
