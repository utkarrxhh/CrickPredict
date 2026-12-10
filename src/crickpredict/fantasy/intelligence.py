"""Conditional fantasy scoring, manual availability, and chronological intervals."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from crickpredict.features.inference import KEYS, METADATA, calendar_dates, require_columns
from crickpredict.features.role_history import normalize_identifiers, validate_unique
from crickpredict.models.preprocessing import CATEGORICAL

PRIMARY = "fantasy_points_bowler_highest_haul_lower"
NON_BOWLER = "fantasy_points_non_bowler_highest_haul_lower"
SCENARIOS = tuple(
    f"fantasy_points_{role}_{haul}_haul_{runout}"
    for role in ("bowler", "non_bowler")
    for haul in ("highest", "cumulative")
    for runout in ("lower", "upper_individual")
)
STATUSES = ("confirmed_starting_xi", "nominated_substitute", "unconfirmed", "unavailable")
QUANTILES = ("conditional_p10", "conditional_median", "conditional_p90")


def candidate_availability(candidates):
    """Resolve explicit probabilities and deterministic availability statuses."""
    require_columns(candidates, [*METADATA, "availability_status"], "Candidates")
    result = candidates[[*KEYS, "availability_status"]].copy().reset_index(drop=True)
    normalize_identifiers(result, KEYS, "Candidates")
    validate_unique(result, KEYS, "Candidates")
    if not result["availability_status"].isin(STATUSES).all():
        raise ValueError("Unknown or missing candidate availability status")
    if "activation_probability" in candidates:
        probability = pd.to_numeric(candidates["activation_probability"], errors="raise")
        if any(isinstance(value, (bool, np.bool_)) for value in candidates["activation_probability"]):
            raise ValueError("Activation probabilities must be numerical proportions")
        result["activation_probability"] = probability.to_numpy(dtype=float, na_value=np.nan)
    else:
        result["activation_probability"] = np.nan
    known = result["activation_probability"].dropna()
    if not known.between(0, 1).all():
        raise ValueError("Activation probabilities must be within [0, 1]")
    for status, expected in (("confirmed_starting_xi", 1.0), ("unavailable", 0.0)):
        mask = result["availability_status"].eq(status)
        supplied = result.loc[mask, "activation_probability"].dropna()
        if not supplied.eq(expected).all():
            raise ValueError(f"Activation probability contradicts {status}")
        result.loc[mask, "activation_probability"] = expected
    return result


def prepare_features(features, numeric):
    required = [*KEYS, "match_date", *numeric, *CATEGORICAL]
    require_columns(features, required, "Fantasy model input")
    if len(set(required)) != len(required) or "match_year" in numeric:
        raise ValueError("Invalid fantasy predictor schema")
    if any(str(name).startswith(("target_", "actual_", "fantasy_points_", "points_"))
           for name in features.columns):
        raise ValueError("Scoring outcomes are prohibited in prediction inputs")
    frame = features[required].copy()
    frame["match_year"] = calendar_dates(frame["match_date"]).dt.year.astype(float)
    if np.isinf(frame[list(numeric)].to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("Infinite fantasy predictor values")
    for name in CATEGORICAL:
        frame[name] = frame[name].astype("string").fillna("__MISSING__").astype(str)
    return frame[[*numeric, "match_year", *CATEGORICAL]]


def raw_predictions(model, encoded):
    with threadpool_limits(limits=2, user_api="openmp"):
        result = np.asarray(model.predict(encoded), dtype=float) if len(encoded) else np.empty(0)
    if result.shape != (len(encoded),) or not np.isfinite(result).all():
        raise ValueError("Invalid fantasy predictions")
    return result


def calibrated_quantiles(prediction, offsets):
    offsets = np.asarray(offsets, dtype=float)
    values = np.asarray(prediction, dtype=float)
    if (offsets.shape != (3,) or not np.isfinite(offsets).all()
            or (np.diff(offsets) < 0).any() or values.ndim != 1 or not np.isfinite(values).all()):
        raise ValueError("Invalid or crossing predictive quantiles")
    return values[:, None] + offsets[None, :]


def candidate_ranks(frame, score, eligible):
    """Rank within each match, breaking score ties by ascending player ID."""
    ordered = frame.loc[eligible & frame[score].notna(), [*KEYS, score]].sort_values(
        ["match_id", score, "player_id"], ascending=[True, False, True],
    )
    return (ordered.groupby("match_id", sort=False).cumcount() + 1).reindex(frame.index).astype("Int64")


class FantasyPredictor:
    """Predict a specified scoring scenario using trusted local artifacts.

    Intervals describe fantasy performance conditional on activation. Manual
    activation scales the mean only. Unknown probabilities leave adjusted
    means and adjusted ranks missing.
    """

    def __init__(self, artifact_directory, inference_engine, advanced_engine):
        directory = Path(artifact_directory)
        self.contract = json.loads((directory / "scoring_contract.json").read_text())
        self.manifest = json.loads((directory / "manifest.json").read_text())
        self.calibration = json.loads((directory / "uncertainty.json").read_text())
        self.inference_engine = inference_engine
        self.advanced_engine = advanced_engine
        self.preprocessor = joblib.load(directory / self.manifest["preprocessor"])
        self.models = {
            scenario: joblib.load(directory / entry["artifact"])
            for scenario, entry in self.manifest["models"].items()
        }
        known = set(inference_engine.numeric_features) | set(advanced_engine.numeric_features)
        if not set(self.manifest["numeric_features"]) <= known:
            raise ValueError("Fantasy and inference feature contracts differ")

    def explain(self, scenario=PRIMARY):
        """Return global permutation importance by source feature group."""
        if scenario not in self.models:
            raise ValueError("Scoring scenario has no fitted fantasy model")
        return dict(self.manifest["models"][scenario]["importance_mae_increase"])

    def predict(self, candidates, scenario=PRIMARY):
        if scenario not in self.models:
            raise ValueError("Scoring scenario has no fitted fantasy model")
        if any(str(name).startswith(("target_", "actual_", "fantasy_points_", "points_"))
               for name in candidates.columns):
            raise ValueError("Scoring outcomes are prohibited in candidate inputs")
        availability = candidate_availability(candidates)
        base = self.inference_engine.generate(candidates)
        numeric = self.manifest["numeric_features"]
        advanced_names = [name for name in numeric if name in self.advanced_engine.numeric_features]
        if advanced_names:
            advanced = self.advanced_engine.generate(candidates)
            pd.testing.assert_frame_equal(
                base[KEYS].astype("string"), advanced[KEYS].astype("string"), check_exact=True,
            )
            base = pd.concat([base, advanced[advanced_names]], axis=1)
        prepared = prepare_features(base, numeric)
        if list(self.preprocessor.feature_names_in_) != list(prepared):
            raise ValueError("Fantasy preprocessor feature order mismatch")
        encoded = np.asarray(self.preprocessor.transform(prepared), dtype=np.float32) if len(prepared) else []
        if len(prepared) and np.isinf(encoded).any():
            raise ValueError("Infinite encoded fantasy inputs")
        expected = raw_predictions(self.models[scenario], encoded)
        intervals = calibrated_quantiles(expected, self.calibration["scenarios"][scenario]["offsets"])
        result = base[METADATA].copy()
        result[KEYS] = result[KEYS].astype("string")
        pd.testing.assert_frame_equal(result[KEYS], availability[KEYS], check_exact=True)
        result["availability_status"] = availability["availability_status"]
        result["activation_probability"] = availability["activation_probability"]
        result["conditional_expected_points"] = expected
        result["participation_adjusted_expected_points"] = expected * result["activation_probability"]
        result[list(QUANTILES)] = intervals
        result["prediction_interval_width"] = result[QUANTILES[2]] - result[QUANTILES[0]]
        available = result["availability_status"].ne("unavailable")
        result["rank"] = candidate_ranks(
            result, "participation_adjusted_expected_points",
            available & result["activation_probability"].gt(0),
        )
        result["conditional_rank"] = candidate_ranks(result, "conditional_expected_points", available)
        result["model_id"] = self.manifest["models"][scenario]["model_id"]
        result["scoring_scenario"] = scenario
        return result
