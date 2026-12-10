"""Chronological ablation and bounded XGBoost tuning for six IPL count targets."""

import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import ParameterSampler
from sklearn.preprocessing import OneHotEncoder
import xgboost as xgb

from crickpredict.features.advanced import NUMERIC_FEATURES
from crickpredict.features.inference import KEYS, calendar_dates
from crickpredict.features.role_history import normalize_identifiers, validate_unique
from scripts.infer_advanced_models_v2 import CATEGORICAL, ExperimentalPredictor, encode, prepare, predict_nonnegative
from scripts.persist_advanced_features_v2 import DATA, GROUPS, MATRIX_NAME, SCHEMA_NAME, digest

ROOT = DATA.parents[1]
DESTINATION = ROOT / "artifacts" / "v2_experiments"
SAVED = ROOT / "artifacts" / "xgboost_benchmark" / "xgboost_validation_predictions.parquet"
TARGETS = tuple("target_" + name for name in (
    "batting_runs", "balls_faced", "wickets", "legal_balls", "bowling_dot_balls", "sixes",
))
TUNE_TARGETS = {"target_batting_runs", "target_wickets", "target_sixes", "target_legal_balls"}
SAVED_METHODS = ("squarederror", "poisson", "hgb", "recent_form", "global_mean")
SEED = 42
TRIALS = 8
BASE = {
    "n_estimators": 350, "max_depth": 3, "learning_rate": 0.03, "min_child_weight": 8,
    "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 8.0, "reg_alpha": 0.1,
    "max_bin": 128, "tree_method": "hist", "n_jobs": 2, "random_state": SEED,
    "verbosity": 0, "objective": "reg:squarederror",
}
SEARCH = {
    "n_estimators": [200, 275, 350, 425],
    "max_depth": [2, 3, 4],
    "learning_rate": [0.025, 0.04, 0.06],
    "min_child_weight": [5, 8, 16, 24],
    "reg_lambda": [4.0, 8.0, 16.0, 24.0],
    "reg_alpha": [0.0, 0.1, 0.4],
    "objective": ["reg:squarederror", "count:poisson"],
}


def model_configurations(schema):
    groups = schema["feature_groups"]
    v1 = groups["V1"]
    full = schema["numeric_features"]
    if (len(v1) != 112 or len(set(full)) != 160 or full != [*v1, *NUMERIC_FEATURES]
            or any(groups[group] != names for group, names in GROUPS.items())
            or any(name.startswith(("target_", "actual_")) for name in full)):
        raise ValueError("V2 schema contract mismatch")
    return {"V1": v1, **{name: [*v1, *groups[name]] for name in GROUPS}, "V2-Full": full}


def indexed(frame, name):
    normalize_identifiers(frame, KEYS, name)
    validate_unique(frame, KEYS, name)
    return frame.set_index(KEYS)


def load_features(data, schema):
    matrix_path = data / MATRIX_NAME
    if digest(matrix_path) != schema["matrix_sha256"]:
        raise ValueError("Persisted matrix fingerprint mismatch")
    matrix = pd.read_parquet(matrix_path)
    if list(matrix) != schema["feature_columns"] or matrix.shape != (24538, 168):
        raise ValueError("Unexpected persisted matrix dimensions")
    feature_index = indexed(matrix, "V2 matrix")
    manifest = pd.read_parquet(
        data / "player_match_temporal_split.parquet",
        columns=[*KEYS, "match_date", "split", "fantasy_eligible_candidate"],
    )
    development = indexed(manifest.loc[manifest["split"].isin(["train", "validation"])].copy(), "Split")
    if not development.index.sort_values().equals(feature_index.index.sort_values()):
        raise ValueError("Matrix and development scope keys differ")
    ordered = feature_index.loc[development.index].reset_index()
    dates = calendar_dates(ordered["match_date"])
    if not dates.eq(calendar_dates(development["match_date"].reset_index(drop=True))).all():
        raise ValueError("Matrix dates differ from the split manifest")
    return chronological_partitions(ordered, development.reset_index(drop=True), dates)


def chronological_partitions(features, manifest, dates):
    years = dates.dt.year
    train = manifest["split"].eq("train")
    validation = manifest["split"].eq("validation")
    if (not (train | validation).all() or not years[train].le(2022).all()
            or not years[validation].isin([2023, 2024]).all()
            or dates[train].max() >= dates[validation].min()):
        raise ValueError("Chronological partition error")
    eligibility = manifest["fantasy_eligible_candidate"]
    if not pd.api.types.is_bool_dtype(eligibility) or eligibility.isna().any():
        raise ValueError("Invalid benchmark eligibility flags")
    masks = {"train": train, "2023": validation & years.eq(2023), "2024": validation & years.eq(2024)}
    partitions = {key: features.loc[mask & eligibility].reset_index(drop=True)
                  for key, mask in masks.items()}
    if [len(frame) for frame in partitions.values()] != [20900, 1768, 1699]:
        raise ValueError("Unexpected benchmark eligibility counts")
    if set(partitions["2023"]["match_id"]) & set(partitions["2024"]["match_id"]):
        raise ValueError("Match overlaps validation years")
    return partitions


def scoped_read(path, features, columns):
    match_ids = sorted(features["match_id"].astype(str).unique())
    return pd.read_parquet(path, columns=[*KEYS, *columns], filters=[("match_id", "in", match_ids)])


def load_labels(data, features):
    raw = indexed(scoped_read(data / "player_match_targets.parquet", features, TARGETS), "Targets")
    key_order = pd.MultiIndex.from_frame(features[KEYS])
    if not raw.index.get_level_values("match_id").isin(key_order.get_level_values("match_id")).all():
        raise ValueError("Out-of-scope targets")
    aligned = raw.loc[key_order]
    values = aligned.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError("Invalid count targets")
    return {target: values[:, index] for index, target in enumerate(TARGETS)}


def saved_predictions(path, features):
    columns = [f"prediction_{target}_{method}" for target in TARGETS for method in SAVED_METHODS]
    raw = indexed(scoped_read(path, features, ["split", "year", *columns]), "Saved benchmark")
    key_order = pd.MultiIndex.from_frame(features[KEYS])
    if (not raw.index.sort_values().equals(key_order.sort_values())
            or not raw["split"].eq("validation").all()
            or set(raw["year"]) != set(calendar_dates(features["match_date"]).dt.year)):
        raise ValueError("Saved benchmark scope differs from evaluation keys")
    aligned = raw.loc[key_order]
    return {name: aligned[name].to_numpy(dtype=float) for name in columns}


def fit_preprocessor(training, numeric):
    transformer = ColumnTransformer(
        [("numeric", "passthrough", [*numeric, "match_year"]),
         ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                       dtype=np.float32), CATEGORICAL)],
        remainder="drop", sparse_threshold=0.0,
    )
    transformer.fit(training)
    return transformer


def rank_inputs(features, actual):
    indexes = features.groupby("match_id", sort=False).indices.values()
    groups = []
    for index in indexes:
        rank = pd.Series(actual[index]).rank().to_numpy(copy=True)
        rank -= rank.mean()
        norm = np.linalg.norm(rank)
        if norm > 0:
            groups.append((index, rank / norm))
    return groups


def metrics(actual, prediction, ranking):
    if prediction.shape != actual.shape or not np.isfinite(prediction).all() or (prediction < 0).any():
        raise ValueError("Invalid evaluation predictions")
    errors = prediction - actual
    correlations = []
    for index, actual_rank in ranking:
        rank = pd.Series(prediction[index]).rank().to_numpy(copy=True)
        rank -= rank.mean()
        norm = np.linalg.norm(rank)
        if norm > 0:
            correlations.append(float(actual_rank @ (rank / norm)))
    return {
        "mae": float(np.abs(errors).mean()), "rmse": float(np.sqrt(np.square(errors).mean())),
        "bias": float(errors.mean()), "spearman": float(np.mean(correlations)) if correlations else None,
        "ranked_matches": len(correlations),
    }


def trial_parameters():
    # Fixed-length trials permit full training-partition fits with no validation
    # outcomes supplied to XGBoost. Estimator count is part of the search.
    for overrides in ParameterSampler(SEARCH, n_iter=TRIALS, random_state=SEED):
        params = BASE | overrides
        if params["objective"] == "count:poisson":
            params["max_delta_step"] = 1.0
        yield params


def fit_model(params, encoded, actual):
    model = xgb.XGBRegressor(**params)
    return model.fit(encoded, actual, verbose=False)


def best_method(scores):
    return min(scores, key=lambda name: (scores[name]["mae"], scores[name]["rmse"], name))


def improvement(reference, experiment):
    return {
        metric: {
            "absolute": reference[metric] - experiment[metric],
            "percent": (100 * (reference[metric] - experiment[metric]) / reference[metric]
                        if reference[metric] else None),
        } for metric in ("mae", "rmse")
    }


def run(data=DATA, destination=DESTINATION, saved_path=SAVED):
    started = perf_counter()
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    schema = json.loads((data / SCHEMA_NAME).read_text())
    configurations = model_configurations(schema)
    partitions = load_features(data, schema)
    train_y = load_labels(data, partitions["train"])
    select_y = load_labels(data, partitions["2023"])
    rankings = {target: rank_inputs(partitions["2023"], select_y[target]) for target in TARGETS}
    saved_2023 = saved_predictions(saved_path, partitions["2023"])

    preprocessors = {}
    training = {}
    selection = {}
    for group, numeric in configurations.items():
        frame = prepare(partitions["train"], numeric)
        preprocessor = fit_preprocessor(frame, numeric)
        preprocessors[group] = preprocessor
        training[group] = encode(preprocessor, frame)
        selection[group] = encode(preprocessor, prepare(partitions["2023"], numeric))

    results = {}
    controls = {}
    challengers = {}
    for target in TARGETS:
        ablation = {}
        best_v2 = None
        for group in configurations:
            model = fit_model(BASE, training[group], train_y[target])
            score = metrics(select_y[target], predict_nonnegative(model, selection[group]), rankings[target])
            ablation[group] = score
            if group == "V1":
                controls[target] = model
            elif best_v2 is None or (score["mae"], score["rmse"]) < (
                ablation[best_v2]["mae"], ablation[best_v2]["rmse"]
            ):
                best_v2 = group
                challengers[target] = model
        selected = ablation[best_v2]
        selected_params = BASE
        trials = []
        if target in TUNE_TARGETS:
            for index, params in enumerate(trial_parameters(), 1):
                model = fit_model(params, training[best_v2], train_y[target])
                score = metrics(select_y[target], predict_nonnegative(model, selection[best_v2]), rankings[target])
                trials.append({"trial": index, "parameters": params, "metrics": score})
                if (score["mae"], score["rmse"]) < (selected["mae"], selected["rmse"]):
                    selected, selected_params = score, params
                    challengers[target] = model

        original_scores = {
            method: metrics(select_y[target], saved_2023[f"prediction_{target}_{method}"], rankings[target])
            for method in SAVED_METHODS
        }
        original_winner = best_method(original_scores)
        references = [ablation["V1"], original_scores[original_winner]]
        qualifies = all(selected["mae"] <= ref["mae"] * 0.995
                        and selected["rmse"] <= ref["rmse"] * 1.01 for ref in references)
        results[target] = {
            "ablation_2023": ablation, "original_scores_2023": original_scores,
            "original_method_selected_2023": original_winner, "trials_2023": trials,
            "best_v2_group": best_v2, "best_v2_parameters": selected_params,
            "best_v2_2023": selected, "selected_2023": best_v2 if qualifies else "V1",
        }
        print(f"{target}: best V2 {best_v2}, selected {results[target]['selected_2023']}", flush=True)

    selection_seconds = perf_counter() - started
    # Selection and the promotion rule are resolved for every target before
    # the evaluation-year labels or saved benchmark predictions are read.
    del training, selection, train_y, select_y
    final_y = load_labels(data, partitions["2024"])
    saved_2024 = saved_predictions(saved_path, partitions["2024"])
    used_groups = {"V1", *(entry["best_v2_group"] for entry in results.values())}
    encoded_2024 = {
        group: encode(preprocessors[group], prepare(partitions["2024"], configurations[group]))
        for group in used_groups
    }
    candidate_predictions = {}
    for target, entry in results.items():
        group = entry["best_v2_group"]
        ranks = rank_inputs(partitions["2024"], final_y[target])
        original_method = entry["original_method_selected_2023"]
        original = metrics(final_y[target], saved_2024[f"prediction_{target}_{original_method}"], ranks)
        fixed_original = metrics(final_y[target], saved_2024[f"prediction_{target}_squarederror"], ranks)
        control = metrics(final_y[target], predict_nonnegative(controls[target], encoded_2024["V1"]), ranks)
        predictions = predict_nonnegative(challengers[target], encoded_2024[group])
        challenger = metrics(final_y[target], predictions, ranks)
        candidate_predictions[target] = predictions
        entry["evaluation_2024"] = {
            "saved_v1_selected_2023": original, "saved_v1_squarederror": fixed_original,
            "retrained_v1": control, "v2_challenger": challenger,
            "challenger_delta_vs_saved_v1": improvement(original, challenger),
            "challenger_delta_vs_retrained_v1": improvement(control, challenger),
        }

    manifest = {
        "status": "experimental", "seed": SEED,
        "versions": {"xgboost": xgb.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__},
        "feature_matrix_sha256": schema["matrix_sha256"],
        "ablation_parameters": BASE, "trial_search": SEARCH, "tuning_trials_per_target": TRIALS,
        "training": "Original eligible training partition through 2022. Models use only training outcomes.",
        "selection": "2023 MAE then RMSE. V2 must beat saved and retrained V1 MAE by at least 0.5% and may worsen either RMSE by at most 1%.",
        "evaluation": "2024 assessed after selections were frozen. V2 challengers reported even when V1 was selected.",
        "preprocessing": "Training-only one-hot encoding of venue/team/opponent, native numerical NaNs, match-year predictor, float32 model input.",
        "ranking": "Unweighted mean of per-match Spearman correlations using average ranks. Omit matches with constant outcomes or predictions.",
        "models": {}, "fallbacks": {},
    }
    for target, entry in results.items():
        manifest["fallbacks"][target] = entry["original_method_selected_2023"]

    # Validate persisted bundles before exposing a new artifact directory.
    with tempfile.TemporaryDirectory(prefix=".v2-experiments-", dir=destination.parent) as staging:
        stage = Path(staging)
        for target, entry in results.items():
            group = entry["selected_2023"]
            if group == "V1":
                continue
            model_path = stage / f"{target}.json"
            preprocessor_path = stage / f"preprocessor_{group}.joblib"
            challengers[target].save_model(model_path)
            if not preprocessor_path.exists():
                joblib.dump(preprocessors[group], preprocessor_path)
            manifest["models"][target] = {
                "group": group, "model": model_path.name, "preprocessor": preprocessor_path.name,
                "numeric_features": configurations[group], "parameters": entry["best_v2_parameters"],
            }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        check = ExperimentalPredictor(stage).predict(partitions["2024"])
        for target in manifest["models"]:
            np.testing.assert_array_equal(check[f"prediction_{target}"], candidate_predictions[target])
        report = {
            "partitions": {name: len(frame) for name, frame in partitions.items()},
            "ablation_fits": len(TARGETS) * len(configurations),
            "optimization_fits": sum(len(entry["trials_2023"]) for entry in results.values()),
            "selection_seconds": round(selection_seconds, 3),
            "execution_seconds": round(perf_counter() - started, 3), "targets": results,
        }
        (stage / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        # mkdir is exclusive, and hard links publish without overwriting files.
        destination.mkdir()
        for file in stage.iterdir():
            os.link(file, destination / file.name)
    return report


if __name__ == "__main__":
    report = run()
    print(f"Completed {report['ablation_fits']} ablation fits and {report['optimization_fits']} trials "
          f"in {report['execution_seconds']} seconds.")
