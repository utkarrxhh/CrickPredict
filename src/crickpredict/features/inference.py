"""Generate historical features for arbitrary match candidates.

No datasets are written or models retrained by this module.
Candidate availability must be established independently.
"""

import numpy as np
import pandas as pd

from .calculations import (
    rolling_features,
    contextual_batting,
    contextual_bowling,
)


KEYS = ["match_id", "player_id"]

METADATA = [
    "match_id",
    "player_id",
    "player_name",
    "match_date",
    "season",
    "venue",
    "team",
    "opponent",
]

# Order must remain identical to the verified calculation source.
RAW_COLUMNS = [
    "batting_runs",
    "balls_faced",
    "is_out",
    "wickets_credited",
    "bowling_runs_conceded",
    "legal_balls_bowled",
    "catches",
    "stumpings",
    "fours",
    "sixes",
    "bowling_dot_balls",
    "run_out_involvements",
    "maiden_overs_candidate",
    "dismissed_for_duck",
]

FLAGS = [
    "roster_listed",
    "participated_regular",
    "has_batted",
    "has_bowled",
    "is_out",
    "dismissed_for_duck",
]

HISTORY_COLUMNS = list(dict.fromkeys(
    KEYS
    + ["match_date", "venue", "opponent"]
    + RAW_COLUMNS
    + FLAGS
))


def calendar_dates(values):
    """Validate date-only, timezone-naive inputs."""

    dates = pd.to_datetime(values, errors="raise")

    if dates.isna().any():
        raise ValueError("Missing match dates")

    if dates.dt.tz is not None:
        raise ValueError(
            "Timezone-aware dates are not supported"
        )

    if not dates.eq(dates.dt.normalize()).all():
        raise ValueError(
            "Match dates must not contain time components"
        )

    return dates.astype("datetime64[ns]")


def require_columns(frame, required, label):

    if not frame.columns.is_unique:
        raise ValueError(
            f"{label}: duplicate column names"
        )

    missing = set(required) - set(frame.columns)

    if missing:
        raise ValueError(
            f"{label}: missing columns {sorted(missing)}"
        )


class InferenceFeatureEngine:
    """Read-only, candidate-independent feature generator."""

    def __init__(self, history, schema):

        require_columns(
            history, HISTORY_COLUMNS, "History"
        )

        self.numeric_features = tuple(
            schema["numeric_features"]
        )

        self.feature_columns = tuple(
            schema["feature_columns"]
        )

        if (
            len(self.numeric_features) != 112
            or len(set(self.numeric_features)) != 112
        ):
            raise ValueError(
                "Expected 112 unique numerical features"
            )

        if (
            len(self.feature_columns) != 120
            or len(set(self.feature_columns)) != 120
        ):
            raise ValueError(
                "Expected 120 unique output columns"
            )

        if set(self.numeric_features) & set(METADATA):
            raise ValueError(
                "Numeric/metadata column overlap"
            )

        if set(self.feature_columns) != (
            set(self.numeric_features) | set(METADATA)
        ):
            raise ValueError(
                "Unexpected feature schema"
            )

        if any(
            col.startswith("target_")
            for col in self.feature_columns
        ):
            raise ValueError(
                "Targets are prohibited in inference output"
            )

        # Only relevant history columns are retained.
        # The caller's DataFrame is never modified.
        frame = history[HISTORY_COLUMNS].copy()

        if frame[KEYS].isna().any().any():
            raise ValueError("Missing historical keys")

        for col in KEYS:
            frame[col] = frame[col].astype("string")

        if frame.duplicated(KEYS).any():
            raise ValueError(
                "Duplicate historical player-match keys"
            )

        frame["match_date"] = calendar_dates(
            frame["match_date"]
        )

        for col in FLAGS:

            if (
                not pd.api.types.is_bool_dtype(frame[col])
                or frame[col].isna().any()
            ):
                raise ValueError(
                    f"Invalid historical flag: {col}"
                )

        for col in RAW_COLUMNS:

            valid_dtype = (
                pd.api.types.is_integer_dtype(frame[col])
                or pd.api.types.is_bool_dtype(frame[col])
            )

            if not valid_dtype or frame[col].isna().any():
                raise ValueError(
                    f"Invalid historical statistic: {col}"
                )

        eligible = (
            frame["roster_listed"]
            | frame["participated_regular"]
        )

        frame = frame.loc[eligible].sort_values(
            ["player_id", "match_date", "match_id"]
        )

        self._groups = {}

        for pid, group in frame.groupby(
            "player_id", sort=False
        ):

            self._groups[str(pid)] = {
                "dates": group["match_date"].to_numpy(
                    dtype="datetime64[ns]"
                ),
                "data": group[RAW_COLUMNS].to_numpy(
                    dtype=np.int64
                ),
                "venue": group["venue"].fillna("").to_numpy(
                    dtype=str
                ),
                "opponent": group["opponent"].fillna("").to_numpy(
                    dtype=str
                ),
                "batted": group["has_batted"].to_numpy(
                    dtype=bool
                ),
                "bowled": group["has_bowled"].to_numpy(
                    dtype=bool
                ),
            }

        self._empty = {
            "dates": np.empty(
                0, dtype="datetime64[ns]"
            ),
            "data": np.empty(
                (0, len(RAW_COLUMNS)), dtype=np.int64
            ),
            "venue": np.empty(0, dtype=str),
            "opponent": np.empty(0, dtype=str),
            "batted": np.empty(0, dtype=bool),
            "bowled": np.empty(0, dtype=bool),
        }

        # Validate mathematical output against the supplied schema.
        probe = self._calculate(
            player_id="__schema_probe__",
            match_date=np.datetime64("2000-01-01", "ns"),
            venue="__probe_venue__",
            opponent="__probe_opponent__",
        )

        if set(probe) != set(self.numeric_features):
            raise ValueError(
                "Calculation functions do not match schema"
            )

    def _calculate(
        self, player_id, match_date, venue, opponent
    ):

        group = self._groups.get(
            str(player_id), self._empty
        )

        dates = group["dates"]

        # side="left" excludes ALL records on the
        # prediction date, as well as all future records.
        end = int(np.searchsorted(
            dates, match_date, side="left"
        ))

        prior_dates = dates[:end]
        prior = group["data"][:end]

        if not np.all(prior_dates < match_date):
            raise RuntimeError(
                "Historical cutoff violation"
            )

        result = rolling_features(
            prior, prior_dates, match_date
        )

        venue_mask = group["venue"][:end] == str(venue)

        opponent_mask = (
            group["opponent"][:end] == str(opponent)
        )

        batted = group["batted"][:end]
        bowled = group["bowled"][:end]

        result.update(contextual_batting(
            prior[venue_mask & batted],
            "venue_batting"
        ))

        result.update(contextual_bowling(
            prior[venue_mask & bowled],
            "venue_bowling"
        ))

        result.update(contextual_batting(
            prior[opponent_mask & batted],
            "opponent_batting"
        ))

        result.update(contextual_bowling(
            prior[opponent_mask & bowled],
            "opponent_bowling"
        ))

        return result

    def generate(self, candidates):
        """Return one model-compatible row per candidate.

        The supplied metadata describes the prediction match.
        No current-match performance fields are consumed.
        """

        require_columns(
            candidates, METADATA, "Candidates"
        )

        # Explicitly reject target columns in candidate input.
        if any(
            str(col).startswith("target_")
            for col in candidates.columns
        ):
            raise ValueError(
                "Candidate input contains target columns"
            )

        frame = candidates[METADATA].copy()

        if frame.isna().any().any():
            raise ValueError(
                "Candidate metadata contains missing values"
            )

        for col in KEYS:
            frame[col] = frame[col].astype("string")

        for col in [
            "match_id", "player_id", "player_name",
            "season", "venue", "team", "opponent"
        ]:

            if frame[col].astype(
                "string"
            ).str.strip().eq("").any():
                raise ValueError(
                    f"Empty candidate metadata: {col}"
                )

        if frame.duplicated(KEYS).any():
            raise ValueError("Duplicate candidate keys")

        if frame["team"].eq(frame["opponent"]).any():
            raise ValueError(
                "Candidate team equals opponent"
            )

        frame["match_date"] = calendar_dates(
            frame["match_date"]
        )

        records = []

        for row in frame.itertuples(index=False):

            values = self._calculate(
                player_id=row.player_id,
                match_date=np.datetime64(
                    row.match_date, "ns"
                ),
                venue=row.venue,
                opponent=row.opponent,
            )

            if set(values) != set(self.numeric_features):
                raise RuntimeError(
                    "Generated feature schema mismatch"
                )

            records.append({
                **row._asdict(),
                **values,
            })

        result = pd.DataFrame.from_records(
            records,
            columns=self.feature_columns
        )

        for col in self.numeric_features:
            result[col] = pd.to_numeric(
                result[col], errors="raise"
            )

        numeric = result[
            list(self.numeric_features)
        ].to_numpy(dtype=np.float64)

        if np.isinf(numeric).any():
            raise RuntimeError(
                "Infinite inference feature values"
            )

        if len(result) != len(frame):
            raise RuntimeError(
                "Candidate coverage mismatch"
            )

        return result
