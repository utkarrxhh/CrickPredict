from pathlib import Path
import json
import gc

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts" / "baseline_models"

KEYS = ["match_id", "player_id"]

TARGETS = {
    "target_batting_runs": ("runs_mean_last_5", "direct"),
    "target_balls_faced": ("balls_faced_last_5", "per_appearance"),
    "target_fours": ("fours_last_5", "per_appearance"),
    "target_sixes": ("sixes_last_5", "per_appearance"),
    "target_wickets": ("wickets_last_5", "per_appearance"),
    "target_bowling_runs": ("bowling_runs_last_5", "per_appearance"),
    "target_legal_balls": ("legal_balls_bowled_last_5", "per_appearance"),
    "target_bowling_dot_balls": ("dot_balls_last_5", "per_appearance"),
    "target_catches": ("catches_last_5", "per_appearance"),
}

CATEGORICAL_COLUMNS = ["venue", "team", "opponent"]


def fail(message):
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
        fail(f"Null player-match key in {name}")

    if frame.duplicated(KEYS).any():
        fail(f"Duplicate player-match key in {name}")

    return frame


def read_only_train_validation(path, columns, match_ids):
    """
    Read only train/validation matches from Parquet.
    This avoids loading final-test target labels.
    """
    schema = pq.read_schema(path)
    match_type = schema.field("match_id").type

    if pa.types.is_string(match_type) or pa.types.is_large_string(match_type):
        filter_ids = [str(value) for value in match_ids]
    elif pa.types.is_integer(match_type):
        filter_ids = [int(value) for value in match_ids]
    else:
        fail(f"Unsupported match_id type in {path}: {match_type}")

    return pd.read_parquet(
        path,
        columns=columns,
        filters=[("match_id", "in", filter_ids)],
        engine="pyarrow",
    )


def calculate_metrics(actual, prediction):
    prediction = np.maximum(
        np.asarray(prediction, dtype=float), 0.0
    )

    actual = np.asarray(actual, dtype=float)

    return {
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(actual, prediction))),
        "bias": float(np.mean(prediction - actual)),
    }


def recent_form_prediction(frame, target, global_mean):
    feature, mode = TARGETS[target]

    values = pd.to_numeric(
        frame[feature], errors="coerce"
    ).to_numpy(dtype=float)

    if mode == "direct":
        predictions = values.copy()

    elif mode == "per_appearance":
        appearances = pd.to_numeric(
            frame["matches_in_last_5"], errors="coerce"
        ).to_numpy(dtype=float)

        predictions = np.divide(
            values,
            appearances,
            out=np.full(len(frame), np.nan, dtype=float),
            where=appearances > 0,
        )

    else:
        fail(f"Unknown recent-form mode for {target}: {mode}")

    predictions[~np.isfinite(predictions)] = global_mean

    return np.maximum(predictions, 0.0)


print("\n========== CRICKPRED BASELINE MODEL ENGINE ==========")

# --------------------------------------------------
# 1. LOAD SPLIT MANIFEST
# --------------------------------------------------

print("\n1. LOADING TEMPORAL SPLIT")

split_path = BASE / "player_match_temporal_split.parquet"

split_frame = normalise_keys(
    pd.read_parquet(split_path),
    "temporal split",
)

scope = split_frame[
    split_frame["split"].isin(["train", "validation"])
    & split_frame["fantasy_eligible_candidate"].astype(bool)
].copy()

if len(scope) != 24367:
    fail(f"Unexpected eligible train/validation count: {len(scope)}")

train_keys = scope[scope["split"] == "train"]
validation_keys = scope[scope["split"] == "validation"]

if len(train_keys) != 20900:
    fail(f"Unexpected training count: {len(train_keys)}")

if len(validation_keys) != 3467:
    fail(f"Unexpected validation count: {len(validation_keys)}")

allowed_match_ids = sorted(
    scope["match_id"].unique().tolist()
)

print("Training records:", len(train_keys))
print("Validation records:", len(validation_keys))
print("Final-test target records loaded: 0")

# --------------------------------------------------
# 2. LOAD FEATURE SCHEMA
# --------------------------------------------------

print("\n2. LOADING FEATURE SCHEMA")

schema = json.loads(
    (BASE / "final_feature_schema.json").read_text(
        encoding="utf-8"
    )
)

numeric_columns = schema["numeric_features"]

if len(numeric_columns) != 112:
    fail(
        f"Expected 112 numeric features in schema, "
        f"found {len(numeric_columns)}"
    )

for column in numeric_columns:
    if column in KEYS:
        fail(f"Identifier incorrectly included as predictor: {column}")

if "season" not in schema["categorical_candidates"]:
    fail("Season categorical field not found in schema.")

if not set(CATEGORICAL_COLUMNS).issubset(
    set(schema["categorical_candidates"])
):
    fail("One or more selected categorical columns are unavailable.")

print("Numeric historical features:", len(numeric_columns))
print("Categorical predictors:", CATEGORICAL_COLUMNS)
print("Raw season category: excluded")
print("Player ID/name: excluded")
print("Match ID: excluded")

# --------------------------------------------------
# 3. LOAD ONLY TRAIN/VALIDATION FEATURES AND TARGETS
# --------------------------------------------------

print("\n3. READING TRAINING AND VALIDATION DATA")

feature_columns = (
    KEYS
    + ["match_date"]
    + numeric_columns
    + CATEGORICAL_COLUMNS
)

feature_columns = list(dict.fromkeys(feature_columns))

features = read_only_train_validation(
    BASE / "player_match_feature_matrix.parquet",
    feature_columns,
    allowed_match_ids,
)

target_columns = KEYS + list(TARGETS.keys())

targets = read_only_train_validation(
    BASE / "player_match_targets.parquet",
    target_columns,
    allowed_match_ids,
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
    fail(f"Unexpected merged dataset size: {len(data)}")

if data["split"].isna().any():
    fail("Split labels missing after merge.")

print("Merged training/validation records:", len(data))
print("Training/validation features loaded successfully")

# --------------------------------------------------
# 4. PREPARE PREDICTORS
# --------------------------------------------------

print("\n4. PREPARING PREDICTORS")

data["match_date"] = pd.to_datetime(
    data["match_date"], errors="raise"
)

data["match_year"] = (
    data["match_date"].dt.year.astype("float64")
)

numeric_predictors = numeric_columns + ["match_year"]
predictor_columns = numeric_predictors + CATEGORICAL_COLUMNS

train = data[data["split"] == "train"].copy()
validation = data[data["split"] == "validation"].copy()

if train["match_date"].max() >= validation["match_date"].min():
    fail("Training and validation dates overlap.")

X_train = train[predictor_columns].copy()
X_validation = validation[predictor_columns].copy()

for column in numeric_predictors:
    X_train[column] = pd.to_numeric(
        X_train[column], errors="raise"
    )
    X_validation[column] = pd.to_numeric(
        X_validation[column], errors="raise"
    )

    train_values = X_train[column].to_numpy(dtype=float)
    validation_values = X_validation[column].to_numpy(dtype=float)

    if np.isinf(train_values).any():
        fail(f"Infinite training feature: {column}")

    if np.isinf(validation_values).any():
        fail(f"Infinite validation feature: {column}")

# Preserve missing numerical values; HistGradientBoostingRegressor
# can learn from NaNs without replacing missing history with zero.

for column in CATEGORICAL_COLUMNS:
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

unseen_categories = {}

for column in CATEGORICAL_COLUMNS:
    known = set(X_train[column].unique())
    observed = set(X_validation[column].unique())
    unseen = sorted(observed - known)

    unseen_categories[column] = unseen

    print(
        f"{column}: training categories={len(known)}, "
        f"unseen validation categories={len(unseen)}"
    )

print("Numerical missing values retained: PASSED")
print("Infinite numerical values: 0")

# --------------------------------------------------
# 5. FIT PREPROCESSOR ON TRAINING DATA ONLY
# --------------------------------------------------

print("\n5. FITTING TRAIN-ONLY CATEGORY ENCODER")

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
            CATEGORICAL_COLUMNS,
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

if not np.isfinite(
    X_train_encoded[~np.isnan(X_train_encoded)]
).all():
    fail("Invalid values found in encoded training matrix.")

if not np.isfinite(
    X_validation_encoded[~np.isnan(X_validation_encoded)]
).all():
    fail("Invalid values found in encoded validation matrix.")

print("Encoded training shape:", X_train_encoded.shape)
print("Encoded validation shape:", X_validation_encoded.shape)
print("One-hot encoding fit on training only: PASSED")
print("Unknown validation categories handled: PASSED")

# --------------------------------------------------
# 6. TRAIN THREE BASELINES PER TARGET
# --------------------------------------------------

print("\n6. TRAINING TARGET MODELS")

ARTIFACTS.mkdir(parents=True, exist_ok=True)

metrics_rows = []
prediction_frame = validation[KEYS + ["split"]].copy()

model_parameters = {
    "max_iter": 120,
    "learning_rate": 0.05,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 40,
    "l2_regularization": 2.0,
    "early_stopping": False,
    "random_state": 42,
}

for target, (recent_feature, recent_mode) in TARGETS.items():

    print(f"\n--- TARGET: {target} ---")

    y_train = pd.to_numeric(
        train[target], errors="raise"
    ).to_numpy(dtype=float)

    y_validation = pd.to_numeric(
        validation[target], errors="raise"
    ).to_numpy(dtype=float)

    if not np.isfinite(y_train).all():
        fail(f"Invalid training labels for {target}")

    if not np.isfinite(y_validation).all():
        fail(f"Invalid validation labels for {target}")

    if (y_train < 0).any() or (y_validation < 0).any():
        fail(f"Negative count targets found for {target}")

    # Baseline 1: global training-set mean.
    global_mean = float(y_train.mean())

    global_prediction = np.full(
        len(y_validation),
        global_mean,
        dtype=float,
    )

    # Baseline 2: recent player form, with global fallback.
    recent_prediction = recent_form_prediction(
        validation,
        target,
        global_mean,
    )

    # Baseline 3: histogram gradient boosting.
    model = HistGradientBoostingRegressor(
        **model_parameters
    )

    model.fit(X_train_encoded, y_train)

    model_prediction = np.maximum(
        model.predict(X_validation_encoded),
        0.0,
    )

    predictions = {
        "global_mean": global_prediction,
        "recent_form": recent_prediction,
        "hist_gradient_boosting": model_prediction,
    }

    y_pred_columns = {
        "global_mean": f"prediction_{target}_global_mean",
        "recent_form": f"prediction_{target}_recent_form",
        "hist_gradient_boosting": f"prediction_{target}_hgb",
    }

    prediction_frame[f"actual_{target}"] = y_validation

    for baseline_name, prediction in predictions.items():
        metric = calculate_metrics(
            y_validation,
            prediction,
        )

        metrics_rows.append({
            "target": target,
            "baseline": baseline_name,
            "train_mean": global_mean,
            "validation_mean": float(y_validation.mean()),
            "validation_zero_rate": float(
                np.mean(y_validation == 0)
            ),
            **metric,
        })

        prediction_frame[
            y_pred_columns[baseline_name]
        ] = prediction

    print(
        "Validation MAE:",
        {
            name: round(
                calculate_metrics(y_validation, pred)["mae"], 4
            )
            for name, pred in predictions.items()
        }
    )

    model_path = ARTIFACTS / f"{target}.joblib"

    joblib.dump(
        {
            "target": target,
            "model": model,
            "preprocessor": preprocessor,
            "numeric_predictors": numeric_predictors,
            "categorical_predictors": CATEGORICAL_COLUMNS,
            "model_parameters": model_parameters,
            "training_rows": len(train),
            "validation_rows": len(validation),
            "target_definition": (
                "Individual historical player-match performance component"
            ),
        },
        model_path,
        compress=3,
    )

    print("Saved:", model_path.name)

    del model
    gc.collect()

# --------------------------------------------------
# 7. SAVE VALIDATION RESULTS
# --------------------------------------------------

print("\n7. SAVING BASELINE METRICS AND PREDICTIONS")

metrics = pd.DataFrame(metrics_rows)

metrics_path = ARTIFACTS / "baseline_metrics.csv"
predictions_path = ARTIFACTS / "validation_predictions.parquet"

metrics.to_csv(metrics_path, index=False)
prediction_frame.to_parquet(predictions_path, index=False)

print("\n========== BASELINE VALIDATION RESULTS ==========")

print(
    metrics[
        ["target", "baseline", "mae", "rmse", "bias"]
    ].to_string(index=False)
)

# --------------------------------------------------
# 8. SAVE METADATA
# --------------------------------------------------

metadata = {
    "status": "BASELINES_TRAINED_VALIDATION_PENDING_REVIEW",
    "training_rows": len(train),
    "validation_rows": len(validation),
    "final_test_labels_loaded": False,
    "numeric_predictors": numeric_predictors,
    "numeric_predictor_count": len(numeric_predictors),
    "categorical_predictors": CATEGORICAL_COLUMNS,
    "excluded_fields": [
        "match_id",
        "player_id",
        "player_name",
        "match_date",
        "season",
    ],
    "derived_fields": ["match_year"],
    "unknown_validation_categories": unseen_categories,
    "categorical_encoder": "OneHotEncoder(handle_unknown='ignore')",
    "missing_numeric_values": (
        "Preserved; handled natively by HistGradientBoostingRegressor"
    ),
    "model": "HistGradientBoostingRegressor",
    "model_parameters": model_parameters,
    "targets": list(TARGETS.keys()),
    "metrics": str(metrics_path.relative_to(ROOT)),
    "validation_predictions": str(predictions_path.relative_to(ROOT)),
    "models_directory": str(ARTIFACTS.relative_to(ROOT)),
}

metadata_path = ARTIFACTS / "baseline_metadata.json"

metadata_path.write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8",
)

print("\n========== BASELINE TRAINING COMPLETE ==========")
print("Training records:", len(train))
print("Validation records:", len(validation))
print("Targets modelled:", len(TARGETS))
print("Models saved:", len(TARGETS))
print("Metrics:", metrics_path)
print("Predictions:", predictions_path)
print("Metadata:", metadata_path)
print("\nFinal test labels loaded: NO")
print("STATUS: BASELINES TRAINED; VALIDATION REVIEW REQUIRED")
