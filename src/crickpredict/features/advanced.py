"""Pre-match opportunity, workload and form from reconstructed role history."""

import numpy as np
import pandas as pd

from .inference import KEYS, METADATA, calendar_dates, require_columns
from .role_history import normalize_identifiers, validate_boolean_column, validate_unique

BANDS = ("early", "middle", "late")
HALF_LIVES = (30, 120)
RECENT_DATES = 5

FLAGS = ["roster_listed", "participated_regular", "observed_opening",
         "batting_entry_ambiguous"]
FIELDS = [
    "observed_batting_entries", "observed_batting_position", "observed_top4",
    "observed_bowling_deliveries", "reconstructed_legal_balls",
    *(f"{band}_legal_balls" for band in BANDS),
    "batting_runs", "balls_faced", "wickets_credited", "bowling_runs_conceded",
    "bowling_dot_balls", "catches",
]
FORM_METRICS = (
    "runs_per_batting_match", "balls_faced_per_batting_match", "batting_strike_rate",
    "wickets_per_bowling_match", "bowling_economy", "bowling_dot_ball_rate",
    "catches_per_eligible_match",
)
NUMERIC_FEATURES = (
    "v2_batting_appearance_rate", "v2_batting_appearance_rate_last5_dates",
    "v2_entry_position_mean", "v2_entry_position_median",
    "v2_entry_position_std", "v2_entry_position_mean_last5_dates",
    "v2_opening_rate_given_entry", "v2_opening_rate_given_entry_last5_dates",
    "v2_top4_rate_given_resolved_entry", "v2_top4_rate_given_resolved_entry_last5_dates",
    "v2_nonopening_entry_tie_rate", "v2_balls_faced_per_eligible_match",
    "v2_bowling_appearance_rate", "v2_bowling_appearance_rate_last5_dates",
    "v2_legal_balls_per_eligible_match", "v2_legal_balls_per_eligible_match_last5_dates",
    "v2_legal_balls_per_bowling_match", "v2_legal_balls_std_given_bowling",
    "v2_legal_balls_per_bowling_match_last5_dates",
    *(f"v2_{band}_legal_ball_share{suffix}"
      for suffix in ("", "_last5_dates") for band in BANDS),
    "v2_late_band_use_rate_given_bowling",
    *(f"v2_ew_{metric}_{days}d" for days in HALF_LIVES for metric in FORM_METRICS),
    "v2_eligible_matches", "v2_days_since_batting", "v2_days_since_bowling",
    "v2_batting_only_rate", "v2_bowling_only_rate", "v2_both_disciplines_rate",
    "v2_neither_discipline_rate", "v2_regular_participation_rate",
)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else np.nan


def _mean(values):
    return _ratio(values.sum(), len(values))


def _std(values):
    return values.std(ddof=1) if len(values) >= 2 else np.nan


def _form(data, days_before, batted, bowled, half_life):
    def weights(mask):
        age = days_before[mask]
        # A common factor cancels in normalized estimates. Anchor at the
        # latest applicable observation to avoid underflow after long gaps.
        return np.exp2(-(age - age[-1]) / half_life) if age.size else age

    batting_weights = weights(batted)
    bowling_weights = weights(bowled)
    eligible_weights = weights(slice(None))
    runs = batting_weights @ data["batting_runs"][batted]
    faced = batting_weights @ data["balls_faced"][batted]
    legal = bowling_weights @ data["reconstructed_legal_balls"][bowled]
    return (
        _ratio(runs, batting_weights.sum()),
        _ratio(faced, batting_weights.sum()),
        _ratio(100 * runs, faced),
        _ratio(bowling_weights @ data["wickets_credited"][bowled], bowling_weights.sum()),
        _ratio(6 * (bowling_weights @ data["bowling_runs_conceded"][bowled]), legal),
        _ratio(bowling_weights @ data["bowling_dot_balls"][bowled], legal),
        _ratio(eligible_weights @ data["catches"], eligible_weights.sum()),
    )


def _calculate(data, days_before, recent):
    batted = data["observed_batting_entries"] > 0
    bowled = data["observed_bowling_deliveries"] > 0
    positions = data["observed_batting_position"]
    entered = positions[batted]
    opened = data["observed_opening"]
    top4 = data["observed_top4"]
    resolved_top4 = batted & np.isfinite(top4)
    nonopening = batted & ~opened
    legal = data["reconstructed_legal_balls"]
    bands = [data[f"{band}_legal_balls"] for band in BANDS]
    batting = (
        _mean(batted), _mean(batted[recent]),
        _mean(entered), np.median(entered) if entered.size else np.nan, _std(entered),
        _mean(positions[recent][batted[recent]]),
        _mean(opened[batted]), _mean(opened[recent][batted[recent]]),
        _mean(top4[resolved_top4]), _mean(top4[recent][resolved_top4[recent]]),
        _mean(data["batting_entry_ambiguous"][nonopening]), _mean(data["balls_faced"]),
    )
    bowling = (
        _mean(bowled), _mean(bowled[recent]), _mean(legal), _mean(legal[recent]),
        _mean(legal[bowled]), _std(legal[bowled]), _mean(legal[recent][bowled[recent]]),
        *(_ratio(band.sum(), legal.sum()) for band in bands),
        *(_ratio(band[recent].sum(), legal[recent].sum()) for band in bands),
        _mean(bands[-1][bowled] > 0),
    )
    usage = (
        len(days_before),
        days_before[batted][-1] if batted.any() else np.nan,
        days_before[bowled][-1] if bowled.any() else np.nan,
        _mean(batted & ~bowled), _mean(bowled & ~batted), _mean(batted & bowled),
        _mean(~batted & ~bowled), _mean(data["participated_regular"]),
    )
    return (
        *batting, *bowling,
        *(value for days in HALF_LIVES for value in _form(data, days_before, batted, bowled, days)),
        *usage,
    )


class AdvancedFeatureEngine:
    """Generate V2 features using a RoleHistoryBuilder result.

    Recent windows cover the last five distinct eligible calendar dates.
    Rates use eligible matches unless named as conditional. Entry summaries
    use observed positions, and standard deviations use sample dispersion.
    Band shares pool legal balls. A bowling appearance includes illegal-only
    spells. Usage rates describe recorded activity and carry no fantasy role.
    """

    numeric_features = NUMERIC_FEATURES
    feature_columns = (*METADATA, *NUMERIC_FEATURES)

    def __init__(self, role_history):
        columns = [*KEYS, "match_date", *FLAGS, *FIELDS]
        require_columns(role_history, columns, "Role history")
        frame = role_history[columns].copy()
        normalize_identifiers(frame, KEYS, "Role history")
        validate_unique(frame, KEYS, "Role history")
        frame["match_date"] = calendar_dates(frame["match_date"])
        for name in FLAGS:
            validate_boolean_column(frame, name)
        for name in FIELDS:
            values = frame[name].to_numpy(dtype=float, na_value=np.nan)
            allowed_missing = name in {"observed_batting_position", "observed_top4"}
            if np.isinf(values).any() or (not allowed_missing and np.isnan(values).any()):
                raise ValueError(f"Invalid role history values: {name}")
            frame[name] = values

        eligible = frame["roster_listed"] | frame["participated_regular"]
        frame = frame.loc[eligible].sort_values(["match_date", "match_id"])
        self._groups = {}
        for player_id, group in frame.groupby("player_id", sort=False):
            dates = group["match_date"].to_numpy(dtype="datetime64[D]")
            distinct_dates = np.unique(dates)
            self._groups[player_id] = (
                dates, distinct_dates,
                {name: group[name].to_numpy() for name in [*FLAGS, *FIELDS]},
            )

    def generate(self, candidates):
        """Return metadata and V2 columns in candidate order."""
        require_columns(candidates, METADATA, "Candidates")
        if any(str(name).startswith("target_") for name in candidates.columns):
            raise ValueError("Candidate input contains target columns")
        frame = candidates[METADATA].copy().reset_index(drop=True)
        normalize_identifiers(frame, KEYS, "Candidates")
        validate_unique(frame, KEYS, "Candidates")
        frame["match_date"] = calendar_dates(frame["match_date"])
        values = np.full((len(frame), len(self.numeric_features)), np.nan)
        values[:, self.numeric_features.index("v2_eligible_matches")] = 0

        candidate_dates = frame["match_date"].to_numpy(dtype="datetime64[D]")
        for row, (player_id, match_date) in enumerate(zip(frame["player_id"], candidate_dates)):
            group = self._groups.get(player_id)
            if group is None:
                continue
            dates, distinct_dates, data = group
            end = dates.searchsorted(match_date, side="left")
            if end == 0:
                continue
            date_end = distinct_dates.searchsorted(match_date, side="left")
            recent_start = dates.searchsorted(distinct_dates[max(0, date_end - RECENT_DATES)])
            prior = {name: column[:end] for name, column in data.items()}
            age = (match_date - dates[:end]).astype(float)
            values[row] = _calculate(prior, age, slice(recent_start, None))

        if np.isinf(values).any():
            raise RuntimeError("Infinite V2 feature values")
        return pd.concat([frame, pd.DataFrame(values, columns=self.numeric_features)], axis=1)
