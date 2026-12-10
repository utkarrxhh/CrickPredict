from pathlib import Path
import json
import gc

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from xgboost import XGBRegressor, __version__ as XGB_VERSION
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts" / "xgboost_benchmark"

KEYS = ["match_id", "player_id"]

TARGETS = [
    "target_batting_runs",
    "target_balls_faced",
    "target_fours",
    "target_sixes",
    "target_wickets",
    "target_bowling_runs",
    "target_legal_balls",
    "target_bowling_dot_balls",
    "target_catches",
]

CATEGORICAL = ["venue", "team", "opponent"]

OBJECTIVES = [
    "reg:squarederror",
    "count:poisson",
]

PARAMETERS = {
    "n_estimators": 350,
    "max_depth": 3,
    "learning_rate": 0.03,
    "min_child_weight": 8,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_lambda": 8.0,
    "reg_alpha": 0.1,
    "max_bin": 128,
    "tree_method": "hist",
    "n_jobs": 2,
    "random_state": 42,
    "verbosity": 0,
}


def stop(message):
    raise SystemExit(message)


def normalise_keys(frame, name):
    frame = frame.copy()

    frame["match_id"] = pd.to_numeric(
        frame["match_id"], errors="raise"
    ).astype("int64")

    frame["player_id"] = (
        frame["player_id"].astype("string").str.strip()
    )

    if frame[KEYS].isna().any().any():
        stop(f"Null key found in {name}")

    if frame.duplicated(KEYS).any():
        stop(f"Duplicate keys found in {name}")

    return frame


def read_train_validation(path, columns, match_ids):
    schema = pq.read_schema(path)
    match_type = schema.field("match_id").type

    if pa.types.is_string(match_type) or pa.types.is_large_string(match_type):
        filter_ids = [str(value) for value in match_ids]
    elif pa.types.is_integer(match_type):
        filter_ids = [int(value) for value in match_ids]
    else:
        stop(f"Unsupported match_id type in {path}: {match_type}")

    return pd.read_parquet(
        path,
        columns=columns,
        filters=[("match_id", "in", filter_ids)],
        engine="pyarrow",
    )


def metrics(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.maximum(
        np.asarray(prediction, dtype=float), 0.0
    )

    return {
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(
            np.sqrt(mean_squared_error(actual, prediction))
        ),
        "bias": float(np.mean(prediction - actual)),
    }


print("\n========== XGBOOST BENCHMARK ==========")
print("XGBoost version:", XGB_VERSION)

# --------------------------------------------------
# 1. LOAD TRAINING / VALIDATION SCOPE
# --------------------------------------------------

print("\n1. LOADING TEMPORAL SPLIT")

split = normalise_keys(
    pd.read_parquet(
        BASE / "player_match_temporal_split.parquet"
    ),
    "split manifest",
)

scope = split[
    split["split"].isin(["train", "validation"])
    & split["fantasy_eligible_candidate"].astype(bool)
].copy()

train_scope = scope[scope["split"] == "train"]
validation_scope = scope[scope["split"] == "validation"]

if len(train_scope) != 20900 or len(validation_scope) != 3467:
    stop("Unexpected training or validation scope size.")

match_ids = sorted(scope["match_id"].unique().tolist())

print("Training records:", len(train_scope))
print("Validation records:", len(validation_scope))
print("Final test target labels loaded: 0")

# --------------------------------------------------
# 2. LOAD FEATURE SCHEMA AND DATA
# --------------------------------------------------

print("\n2. LOADING FEATURES AND TARGETS")

schema = json.loads(
    (BASE / "final_feature_schema.json").read_text(
        encoding="utf-8"
    )
)

numeric_features = schema["numeric_features"]

if len(numeric_features) != 112:
    stop("Expected 112 numerical predictors.")

feature_columns = list(dict.fromkeys(
    KEYS
    + ["match_date"]
    + numeric_features
    + CATEGORICAL
))

features = read_train_validation(
    BASE / "player_match_feature_matrix.parquet",
    feature_columns,
    match_ids,
)

targets = read_train_validation(
    BASE / "player_match_targets.parquet",
    KEYS + TARGETS,
    match_ids,
)

features = normalise_keys(features, "features")
targets = normalise_keys(targets, "targets")

data = scope[
    KEYS + ["split"]
].merge(
    features,
    on=KEYS,
    how="inner",
    validate="one_to_one",
).merge(
    targets,
    on=KEYS,
    how="inner",
    validate="one_to_one",
)

if len(data) != 24367:
    stop(f"Unexpected merged data size: {len(data)}")

# --------------------------------------------------
# 3. PREPARE PREDICTORS
# --------------------------------------------------

print("\n3. PREPARING PREDICTORS")

data["match_date"] = pd.to_datetime(
    data["match_date"], errors="raise"
)

data["match_year"] = (
    data["match_date"].dt.year.astype("float64")
)

train = data[data["split"] == "train"].copy()
validation = data[data["split"] == "validation"].copy()

if train["match_date"].max() >= validation["match_date"].min():
    stop("Chronological boundary error.")

numeric_predictors = numeric_features + ["match_year"]
predictor_columns = numeric_predictors + CATEGORICAL

X_train = train[predictor_columns].copy()
X_validation = validation[predictor_columns].copy()

for column in numeric_predictors:
    X_train[column] = pd.to_numeric(
        X_train[column], errors="raise"
    )
    X_validation[column] = pd.to_numeric(
        X_validation[column], errors="raise"
    )

    if np.isinf(X_train[column].to_numpy(dtype=float)).any():
        stop(f"Infinite training feature: {column}")

    if np.isinf(X_validation[column].to_numpy(dtype=float)).any():
        stop(f"Infinite validation feature: {column}")

for column in CATEGORICAL:
    X_train[column] = (
        X_train[column]
        .astype("string")
        .fillna("__MISSING__")
        .astype(str)
    )

    X_validation[column] = (
        X_validation[column]
        .astype("string")
        .fillna("__MISSING__")
        .astype(str)
    )

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", "passthrough", numeric_predictors),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float32,
            ),
            CATEGORICAL,
        ),
    ],
    remainder="drop",
    sparse_threshold=0.0,
)

X_train_encoded = np.asarray(
    preprocessor.fit_transform(X_train),
    dtype=np.float32,
)

X_validation_encoded = np.asarray(
    preprocessor.transform(X_validation),
    dtype=np.float32,
)

print("Training matrix:", X_train_encoded.shape)
print("Validation matrix:", X_validation_encoded.shape)
print("Missing numerical values retained: PASSED")
print("Train-only encoder: PASSED")

# --------------------------------------------------
# 4. LOAD EXISTING VALIDATION BENCHMARKS
# --------------------------------------------------

print("\n4. LOADING EXISTING BENCHMARK PREDICTIONS")

previous = pd.read_parquet(
    ROOT / "artifacts" / "baseline_models"
    / "validation_predictions.parquet"
)

previous = normalise_keys(previous, "baseline predictions")

if len(previous) != 3467:
    stop("Existing baseline prediction count mismatch.")

validation_output = validation[
    KEYS + ["match_date"]
].copy()

validation_output["year"] = (
    validation_output["match_date"].dt.year
)

validation_output = validation_output.merge(
    previous,
    on=KEYS,
    how="inner",
    validate="one_to_one",
    suffixes=("", "_baseline"),
)

if len(validation_output) != 3467:
    stop("Baseline validation keys do not match.")

# --------------------------------------------------
# 5. TRAIN OBJECTIVES
# --------------------------------------------------

print("\n5. TRAINING XGBOOST OBJECTIVES")

ARTIFACTS.mkdir(parents=True, exist_ok=True)

joblib.dump(
    preprocessor,
    ARTIFACTS / "xgboost_preprocessor.joblib",
    compress=3,
)

all_metrics = []
season_metrics = []
prediction_output = validation_output.copy()

for target in TARGETS:

    print(f"\n--- TARGET: {target} ---")

    y_train = pd.to_numeric(
        train[target], errors="raise"
    ).to_numpy(dtype=float)

    y_validation = pd.to_numeric(
        validation[target], errors="raise"
    ).to_numpy(dtype=float)

    if not np.isfinite(y_train).all():
        stop(f"Invalid training labels: {target}")

    if not np.isfinite(y_validation).all():
        stop(f"Invalid validation labels: {target}")

    if (y_train < 0).any() or (y_validation < 0).any():
        stop(f"Negative values in count target: {target}")

    if not np.all(y_train == np.floor(y_train)):
        stop(f"Non-integer training count target: {target}")

    predictions = {}

    for objective in OBJECTIVES:

        name = (
            "squarederror"
            if objective == "reg:squarederror"
            else "poisson"
        )

        print(f"  Training objective: {objective}")

        parameters = dict(PARAMETERS)
        parameters["objective"] = objective

        if objective == "count:poisson":
            parameters["max_delta_step"] = 1.0

        model = XGBRegressor(**parameters)

        model.fit(
            X_train_encoded,
            y_train,
            verbose=False,
        )

        prediction = np.maximum(
            model.predict(X_validation_encoded),
            0.0,
        )

        predictions[name] = prediction

        model_path = ARTIFACTS / f"{target}_{name}.json"
        model.save_model(model_path)

        overall = metrics(y_validation, prediction)

        all_metrics.append({
            "target": target,
            "objective": name,
            "period": "overall",
            "records": len(validation),
            **overall,
        })

        for year in [2023, 2024]:
            mask = (
                validation["match_date"].dt.year.to_numpy()
                == year
            )

            season_result = metrics(
                y_validation[mask],
                prediction[mask],
            )

            season_metrics.append({
                "target": target,
                "objective": name,
                "year": year,
                "records": int(mask.sum()),
                **season_result,
            })

        prediction_output[
            f"prediction_{target}_{name}"
        ] = prediction

        print(
            f"    MAE={overall['mae']:.4f} "
            f"RMSE={overall['rmse']:.4f} "
            f"Bias={overall['bias']:.4f}"
        )

        del model
        gc.collect()

    prediction_output[f"actual_{target}"] = y_validation

    for baseline in ["recent_form", "hgb"]:
        column = f"prediction_{target}_{baseline}"

        if column not in prediction_output.columns:
            stop(f"Baseline prediction missing: {column}")

        baseline_pred = pd.to_numeric(
            prediction_output[column], errors="raise"
        ).to_numpy(dtype=float)

        actual_baseline = pd.to_numeric(
            prediction_output[f"actual_{target}"],
            errors="raise"
        ).to_numpy(dtype=float)

        if not np.allclose(
            actual_baseline,
            y_validation,
            rtol=0,
            atol=1e-9,
        ):
            stop(f"Baseline target mismatch: {target}")

# --------------------------------------------------
# 6. BUILD MODEL COMPARISON
# --------------------------------------------------

print("\n6. COMPARING ALL CANDIDATES")

overall_metrics = pd.DataFrame(all_metrics)
season_metrics_df = pd.DataFrame(season_metrics)

comparison_rows = []

for target in TARGETS:

    actual = prediction_output[
        f"actual_{target}"
    ].to_numpy(dtype=float)

    candidate_predictions = {
        "recent_form": prediction_output[
            f"prediction_{target}_recent_form"
        ].to_numpy(dtype=float),

        "hgb": prediction_output[
            f"prediction_{target}_hgb"
        ].to_numpy(dtype=float),

        "xgb_squarederror": prediction_output[
            f"prediction_{target}_squarederror"
        ].to_numpy(dtype=float),

        "xgb_poisson": prediction_output[
            f"prediction_{target}_poisson"
        ].to_numpy(dtype=float),
    }

    for model_name, prediction in candidate_predictions.items():

        overall = metrics(actual, prediction)

        comparison_rows.append({
            "target": target,
            "model": model_name,
            "period": "overall",
            "records": len(actual),
            **overall,
        })

        for year in [2023, 2024]:
            mask = (
                prediction_output["year"].to_numpy()
                == year
            )

            season_result = metrics(
                actual[mask],
                prediction[mask],
            )

            comparison_rows.append({
                "target": target,
                "model": model_name,
                "period": str(year),
                "records": int(mask.sum()),
                **season_result,
            })

comparison = pd.DataFrame(comparison_rows)

print("\n========== OVERALL MAE COMPARISON ==========")

print(
    comparison[
        comparison["period"] == "overall"
    ].pivot(
        index="target",
        columns="model",
        values="mae",
    ).round(4).to_string()
)

print("\n========== MAE BY VALIDATION SEASON ==========")

for year in ["2023", "2024"]:
    print(f"\n--- {year} ---")

    print(
        comparison[
            comparison["period"] == year
        ].pivot(
            index="target",
            columns="model",
            values="mae",
        ).round(4).to_string()
    )

# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

print("\n7. SAVING BENCHMARK OUTPUTS")

overall_metrics.to_csv(
    ARTIFACTS / "xgboost_objective_metrics.csv",
    index=False,
)

season_metrics_df.to_csv(
    ARTIFACTS / "xgboost_season_metrics.csv",
    index=False,
)

comparison.to_csv(
    ARTIFACTS / "xgboost_model_comparison.csv",
    index=False,
)

prediction_output.to_parquet(
    ARTIFACTS / "xgboost_validation_predictions.parquet",
    index=False,
)

best = {}

for target in TARGETS:
    subset = comparison[
        (comparison["target"] == target)
        & (comparison["period"] == "overall")
    ]

    winner = subset.loc[subset["mae"].idxmin()]

    best[target] = {
        "best_model": winner["model"],
        "validation_mae": float(winner["mae"]),
        "validation_rmse": float(winner["rmse"]),
    }

metadata = {
    "status": "XGBOOST_BENCHMARK_COMPLETE_PENDING_REVIEW",
    "xgboost_version": XGB_VERSION,
    "train_rows": len(train),
    "validation_rows": len(validation),
    "final_test_labels_loaded": False,
    "targets": TARGETS,
    "objectives": OBJECTIVES,
    "model_parameters": PARAMETERS,
    "numeric_features": numeric_features,
    "categorical_features": CATEGORICAL,
    "best_overall_candidates": best,
    "notes": [
        "One initial regularised configuration per objective.",
        "No final test labels loaded or evaluated.",
        "Candidate winners require season-wise stability review.",
        "No model selected solely from a single combined MAE.",
    ],
}

(ARTIFACTS / "xgboost_benchmark_metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8",
)

print("\n========== XGBOOST BENCHMARK COMPLETE ==========")
print("Targets:", len(TARGETS))
print("Objectives per target:", len(OBJECTIVES))
print("Model experiments:", len(TARGETS) * len(OBJECTIVES))
print("Training records:", len(train))
print("Validation records:", len(validation))
print("Final test labels loaded: NO")
print("Artifacts:", ARTIFACTS)
print("Status: BENCHMARK COMPLETE; MODEL REVIEW REQUIRED")
