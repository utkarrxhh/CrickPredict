import json
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest

from crickpredict.features.advanced import AdvancedFeatureEngine, FIELDS, FLAGS as ROLE_FLAGS
from crickpredict.features.inference import (
    FLAGS, HISTORY_COLUMNS, KEYS, METADATA, RAW_COLUMNS, InferenceFeatureEngine,
)
from scripts.infer_advanced_models_v2 import ExperimentalPredictor, encode, prepare, predict_nonnegative
from scripts.persist_advanced_features_v2 import DATA, SCHEMA_NAME, publish
from scripts.train_advanced_models_v2 import (
    BASE, TARGETS, TRIALS, chronological_partitions, fit_model, fit_preprocessor,
    load_features, load_labels, metrics, model_configurations, rank_inputs, trial_parameters,
)


@pytest.fixture(scope="module")
def development():
    schema = json.loads((DATA / SCHEMA_NAME).read_text())
    return schema, load_features(DATA, schema)


def test_feature_matrix_scope_and_training_alignment(development):
    schema, partitions = development
    configs = model_configurations(schema)
    assert [len(names) for names in configs.values()] == [112, 124, 126, 126, 120, 160]
    assert all(not name.startswith("target_") for name in configs["V2-Full"])
    assert [len(partitions[key]) for key in ("train", "2023", "2024")] == [20900, 1768, 1699]
    train, selection, evaluation = (partitions[name] for name in ("train", "2023", "2024"))
    assert train["match_date"].max() < selection["match_date"].min()
    assert selection["match_date"].max() < evaluation["match_date"].min()
    assert len(schema["source_fingerprints"]) == 6

    subset = train.iloc[[50, 3, 15]].copy()
    expected_ids = sorted(subset["match_id"].astype(str).unique())
    reader = pd.read_parquet
    with patch.object(pd, "read_parquet", wraps=reader) as scoped_read:
        labels = load_labels(DATA, subset)
    assert scoped_read.call_count == 1
    assert scoped_read.call_args.kwargs["filters"] == [("match_id", "in", expected_ids)]

    reordered = load_labels(DATA, subset.iloc[::-1])
    for target in TARGETS:
        np.testing.assert_array_equal(labels[target], reordered[target][::-1])


def test_chronology_rejects_relabelled_validation_year():
    dates = pd.Series(pd.to_datetime(["2022-01-01", "2024-01-01"]))
    split = pd.DataFrame({"split": ["train", "train"], "fantasy_eligible_candidate": True})
    with pytest.raises(ValueError, match="Chronological"):
        chronological_partitions(pd.DataFrame(index=dates.index), split, dates)


def test_training_only_preprocessor_and_outcome_rejection(development):
    schema, partitions = development
    numeric = model_configurations(schema)["V2-Full"]
    train = partitions["train"].iloc[:24]
    validation = partitions["2023"].iloc[:10].copy()
    validation["venue"] = "V2 unseen venue fixture"
    validation.loc[0, numeric[-1]] = np.nan
    prepared = prepare(train, numeric)
    preprocessor = fit_preprocessor(prepared, numeric)
    output = encode(preprocessor, prepare(validation, numeric))
    assert "V2 unseen venue fixture" not in preprocessor.named_transformers_["categorical"].categories_[0]
    assert np.isnan(output[0, len(numeric) - 1])
    assert not np.isinf(output).any()
    with pytest.raises(ValueError, match="Outcomes"):
        prepare(validation.assign(target_batting_runs=1), numeric)


def test_seeded_parameters_and_within_match_rank():
    trials = list(trial_parameters())
    assert trials == list(trial_parameters())
    assert len(trials) == TRIALS
    assert len({json.dumps(params, sort_keys=True) for params in trials}) == TRIALS
    assert all(params["random_state"] == BASE["random_state"] and params["n_jobs"] <= 2 for params in trials)
    groups = pd.DataFrame({"match_id": ["a", "a", "b", "b", "c", "c"]})
    actual = np.array([1., 3., 0., 2., 1., 1.])
    prediction = np.array([2., 4., 4., 2., 0., 1.])
    result = metrics(actual, prediction, rank_inputs(groups, actual))
    assert result["spearman"] == pytest.approx(0)
    assert result["ranked_matches"] == 2


def test_overwrite_protection(tmp_path):
    path = tmp_path / "player_match_advanced_features_v2.parquet"
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        publish(tmp_path)
    assert path.read_bytes() == b"existing"


def test_inference_contract_and_nonnegative_predictions(development, tmp_path):
    schema, partitions = development
    numeric = model_configurations(schema)["V2-Full"]
    train = partitions["train"].iloc[:50]
    prepared = prepare(train, numeric)
    preprocessor = fit_preprocessor(prepared, numeric)
    model = fit_model(BASE | {"n_estimators": 2}, encode(preprocessor, prepared), np.arange(len(train)))
    model.save_model(tmp_path / "model.json")
    joblib.dump(preprocessor, tmp_path / "preprocessor.joblib")
    target = TARGETS[0]
    (tmp_path / "manifest.json").write_text(json.dumps({"models": {target: {
        "group": "V2-Full", "numeric_features": numeric,
        "preprocessor": "preprocessor.joblib", "model": "model.json",
    }}}))

    v1_schema = json.loads((DATA / "final_feature_schema.json").read_text())
    original_history = pd.DataFrame({name: pd.Series(dtype=(
        bool if name in FLAGS else int if name in RAW_COLUMNS else object
    )) for name in HISTORY_COLUMNS})
    role_history = pd.DataFrame({name: pd.Series(dtype=(
        bool if name in ROLE_FLAGS else float if name in FIELDS else object
    )) for name in [*KEYS, "match_date", *ROLE_FLAGS, *FIELDS]})
    future = train.loc[:1, METADATA].copy()
    future["match_id"] = "V2-test-future"
    future["match_date"] = pd.Timestamp("2027-01-01")
    future["player_id"] = ["cold-2", "cold-1"]
    v1 = InferenceFeatureEngine(original_history, v1_schema).generate(future)
    v2 = AdvancedFeatureEngine(role_history).generate(future)
    features = pd.concat([v1, v2[list(AdvancedFeatureEngine.numeric_features)]], axis=1)
    predictor = ExperimentalPredictor(tmp_path)
    result = predictor.predict(features)
    assert result["player_id"].tolist() == ["cold-2", "cold-1"]
    values = result[f"prediction_{target}"].to_numpy()
    assert np.isfinite(values).all() and (values >= 0).all()
    np.testing.assert_array_equal(values, predict_nonnegative(model, encode(
        preprocessor, prepare(features, numeric),
    )))
    assert predictor.predict(features.iloc[:0]).empty
