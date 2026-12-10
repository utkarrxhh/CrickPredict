"""Apply selected experimental XGBoost bundles to a V1/V2 feature matrix."""

import json
from pathlib import Path

import joblib
import numpy as np
from xgboost import XGBRegressor

from crickpredict.features.inference import KEYS, calendar_dates, require_columns
from crickpredict.features.role_history import normalize_identifiers, validate_unique

CATEGORICAL = ["venue", "team", "opponent"]


def prepare(features, numeric):
    columns = [*KEYS, "match_date", *numeric, *CATEGORICAL]
    require_columns(features, columns, "Model input")
    if any(str(name).startswith(("target_", "actual_")) for name in features.columns):
        raise ValueError("Outcomes are prohibited in prediction inputs")
    if len(set(columns)) != len(columns) or "match_year" in numeric:
        raise ValueError("Invalid predictor schema")
    frame = features[columns].copy()
    normalize_identifiers(frame, KEYS, "Model input")
    validate_unique(frame, KEYS, "Model input")
    frame["match_year"] = calendar_dates(frame["match_date"]).dt.year.astype(float)
    if np.isinf(frame[numeric].to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("Infinite predictor values")
    for name in CATEGORICAL:
        frame[name] = frame[name].astype("string").fillna("__MISSING__").astype(str)
    return frame[[*numeric, "match_year", *CATEGORICAL]]


def encode(preprocessor, prepared):
    if list(preprocessor.feature_names_in_) != list(prepared):
        raise ValueError("Preprocessor predictor order mismatch")
    if prepared.empty:
        return np.empty((0, len(preprocessor.get_feature_names_out())), dtype=np.float32)
    values = np.asarray(preprocessor.transform(prepared), dtype=np.float32)
    if np.isinf(values).any():
        raise ValueError("Infinite encoded features")
    return values


def predict_nonnegative(model, values):
    prediction = np.asarray(model.predict(values), dtype=float) if len(values) else np.empty(0)
    if prediction.shape != (len(values),) or not np.isfinite(prediction).all():
        raise ValueError("Invalid model predictions")
    return np.maximum(prediction, 0)


class ExperimentalPredictor:
    """Load trusted local artifacts for selected experimental targets."""

    def __init__(self, directory):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text())
        self.models = {}
        preprocessors = {}
        for target, entry in manifest["models"].items():
            group = entry["group"]
            if group not in preprocessors:
                preprocessors[group] = joblib.load(directory / entry["preprocessor"])
            model = XGBRegressor(n_jobs=2)
            model.load_model(directory / entry["model"])
            self.models[target] = (entry["numeric_features"], preprocessors[group], model)

    def predict(self, features):
        require_columns(features, KEYS, "Candidates")
        result = features[KEYS].copy()
        normalize_identifiers(result, KEYS, "Candidates")
        validate_unique(result, KEYS, "Candidates")
        if any(str(name).startswith(("target_", "actual_")) for name in features.columns):
            raise ValueError("Outcomes are prohibited in prediction inputs")
        for target, (numeric, preprocessor, model) in self.models.items():
            values = encode(preprocessor, prepare(features, numeric))
            result[f"prediction_{target}"] = predict_nonnegative(model, values)
        return result
