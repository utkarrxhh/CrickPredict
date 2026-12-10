import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from crickpredict.fantasy.intelligence import (
    NON_BOWLER, PRIMARY, FantasyPredictor, calibrated_quantiles, candidate_availability,
    prepare_features,
)
from crickpredict.features.advanced import AdvancedFeatureEngine, FIELDS, FLAGS as ROLE_FLAGS
from crickpredict.features.inference import FLAGS, HISTORY_COLUMNS, KEYS, METADATA, RAW_COLUMNS, InferenceFeatureEngine
from scripts.persist_advanced_features_v2 import DATA, SCHEMA_NAME, digest
from scripts.train_advanced_models_v2 import load_features
from scripts.train_fantasy_intelligence import (
    ARTIFACTS, DESTINATION, calibration_offsets, fantasy_metrics, interval_metrics,
    load_scores, statistical_form, verify_scores,
)


@pytest.fixture(scope="module")
def partitions():
    return load_features(DATA, json.loads((DATA / SCHEMA_NAME).read_text()))


def pool():
    candidates = pd.DataFrame([
        dict(zip(METADATA, ["test-future", player, player, "2027-01-01", "2027", "V", "T", "O"]))
        for player in ("z", "a", "b", "c")
    ])
    candidates["availability_status"] = [
        "confirmed_starting_xi", "nominated_substitute", "unconfirmed", "unavailable",
    ]
    candidates["activation_probability"] = [np.nan, 0.4, np.nan, np.nan]
    candidates.index = [5, 4, 4, 2]
    return candidates


def test_target_alignment_scoring_and_development_filters(partitions):
    selected = partitions["2023"]
    matches = selected["match_id"].unique()[:2]
    features = selected.loc[selected["match_id"].isin(matches)].iloc[::-1].reset_index(drop=True)
    with patch.object(pd, "read_parquet", wraps=pd.read_parquet) as reader:
        scores = load_scores(DATA, features)
    assert reader.call_args.kwargs["filters"] == [("match_id", "in", sorted(map(int, matches)))]
    pd.testing.assert_frame_equal(scores[KEYS], features[KEYS].astype("string"))
    for field, value in [
        (NON_BOWLER, np.nan), ("points_runout_max_individual", -1),
        ("substitute_bonus_included_in_historical_target", True),
    ]:
        changed = scores.copy()
        changed.loc[0, field] = value
        with pytest.raises(ValueError):
            verify_scores(changed)
    with pytest.raises(ValueError, match="differ"):
        load_scores(DATA, features.iloc[:-1])


def test_holdout_rejected_before_any_fantasy_outcome_read(partitions):
    manifest = pd.read_parquet(DATA / "match_temporal_split.parquet", columns=["match_id", "split"])
    held_id = str(manifest.loc[manifest["split"].eq("test"), "match_id"].iloc[0])
    forbidden = partitions["2023"].iloc[:1].assign(match_id=held_id)
    with patch.object(pd, "read_parquet", wraps=pd.read_parquet) as reader:
        with pytest.raises(ValueError, match="restricted"):
            load_scores(DATA, forbidden)
    assert reader.call_count == 1
    assert reader.call_args.args[0].name == "match_temporal_split.parquet"


def test_historical_form_same_day_future_and_cold_start():
    history = pd.DataFrame({
        "player_id": ["a", "a", "a", "a"], "match_date": [
            "2023-01-01", "2023-01-03", "2023-01-04", "2023-01-05",
        ], PRIMARY: [-2., 4., 500., 900.],
    })
    candidates = pd.DataFrame({"player_id": ["a", "cold"], "match_date": ["2023-01-04"] * 2})
    before = history.copy()
    for name, result in statistical_form(history, candidates, 10).items():
        np.testing.assert_array_equal(result, [1, 10], err_msg=name)
    history.loc[2:, PRIMARY] = [-500, -900]
    for name, result in statistical_form(history, candidates, 10).items():
        np.testing.assert_array_equal(result, [1, 10], err_msg=name)
    pd.testing.assert_frame_equal(history.iloc[:2], before.iloc[:2])


def test_calibration_and_top_five_negative_outcomes():
    offsets = calibration_offsets(np.array([-10., 0., 10.]), np.zeros(3))
    scores = calibrated_quantiles(np.array([-5., -4.]), offsets)
    assert (np.diff(scores, axis=1) >= 0).all()
    assert scores[0, 1] == -5
    assert interval_metrics(np.array([-5., -4.]), np.array([-5., -4.]), offsets)["coverage"] == 1
    with pytest.raises(ValueError, match="crossing"):
        calibrated_quantiles(np.zeros(1), [3, 2, 1])
    players = pd.DataFrame({"match_id": ["m"] * 6, "player_id": list("fedcba")})
    actual = np.array([-5., -4., -3., -2., -1., 0.])
    metrics = fantasy_metrics(players, actual, np.zeros(6))
    assert metrics["top5_precision"] == metrics["top5_recall"] == 1
    assert metrics["top5_realized_points"] == -2
    assert metrics["spearman"] is None


@pytest.mark.parametrize("index,value", [(0, 0.8), (1, -0.1), (1, np.inf), (1, True), (3, 0.5)])
def test_invalid_activation_probability(index, value):
    candidates = pool()
    candidates["activation_probability"] = candidates["activation_probability"].astype(object)
    candidates.iloc[index, candidates.columns.get_loc("activation_probability")] = value
    with pytest.raises(ValueError):
        candidate_availability(candidates)


def test_persisted_preprocessing_uses_training_categories_only(partitions):
    manifest = json.loads((DESTINATION / "manifest.json").read_text())
    import joblib

    encoder = joblib.load(DESTINATION / manifest["preprocessor"]).named_transformers_["categorical"]
    features = prepare_features(partitions["train"], manifest["numeric_features"])
    for column, categories in zip(("venue", "team", "opponent"), encoder.categories_):
        assert set(categories) == set(features[column])
    with pytest.raises(ValueError, match="outcomes"):
        prepare_features(partitions["train"].assign(fantasy_points_invalid=1), manifest["numeric_features"])


def test_calibration_block_is_chronological(partitions):
    calibration = json.loads((DESTINATION / "uncertainty.json").read_text())
    dates = pd.to_datetime(partitions["2023"]["match_date"])
    start = pd.Timestamp(calibration["calibration_start"])
    assert dates.min() < start <= dates.max() < pd.to_datetime(partitions["2024"]["match_date"]).min()
    for scenario in (PRIMARY, NON_BOWLER):
        fitted = calibration["scenarios"][scenario]
        assert fitted["rows"] == int(dates.ge(start).sum())
        assert len(fitted["offsets"]) == 3 and np.all(np.diff(fitted["offsets"]) >= 0)


def test_cold_start_negative_predictions_availability_and_artifact_preservation():
    protected = [
        DATA / "final_feature_schema.json",
        DATA / "player_match_fantasy_points.parquet",
        ARTIFACTS / "baseline_models" / "target_batting_runs.joblib",
        ARTIFACTS / "v2_experiments" / "target_batting_runs.json",
    ]

    def signatures():
        return [(path.stat().st_size, path.stat().st_mtime_ns,
                 digest(path) if path.suffix != ".parquet" else None) for path in protected]

    original = signatures()
    schema = json.loads(protected[0].read_text())
    raw = pd.DataFrame({name: pd.Series(dtype=(
        bool if name in FLAGS else int if name in RAW_COLUMNS else object
    )) for name in HISTORY_COLUMNS})
    roles = pd.DataFrame({name: pd.Series(dtype=(
        bool if name in ROLE_FLAGS else float if name in FIELDS else object
    )) for name in [*KEYS, "match_date", *ROLE_FLAGS, *FIELDS]})
    engine = FantasyPredictor(DESTINATION, InferenceFeatureEngine(raw, schema), AdvancedFeatureEngine(roles))
    candidates = pool()
    before = candidates.copy(deep=True)
    actual = engine.predict(candidates)
    assert np.isfinite(actual["conditional_expected_points"]).all()
    assert actual["prediction_interval_width"].gt(0).all()
    assert engine.explain()
    assert engine.predict(candidates, NON_BOWLER)["scoring_scenario"].eq(NON_BOWLER).all()
    assert engine.predict(candidates.iloc[:0]).empty

    class NegativeModel:
        def predict(self, features):
            return np.full(len(features), -10.)

    engine.models[PRIMARY] = NegativeModel()
    result = engine.predict(candidates)
    assert result["player_id"].tolist() == ["z", "a", "b", "c"]
    assert result["conditional_expected_points"].eq(-10).all()
    adjusted = result["participation_adjusted_expected_points"].tolist()
    assert adjusted[:2] == [-10, -4] and np.isnan(adjusted[2]) and adjusted[3] == 0
    assert result["rank"].iloc[:2].tolist() == [2, 1] and result["rank"].iloc[2:].isna().all()
    assert result["conditional_rank"].iloc[:3].tolist() == [3, 1, 2]
    pd.testing.assert_frame_equal(candidates, before)
    assert signatures() == original
