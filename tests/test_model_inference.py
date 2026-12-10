"""Read-only tests for the permanent model prediction interface."""

from pathlib import Path
import hashlib
import json
import unittest

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from crickpredict.features import InferenceFeatureEngine
from crickpredict.features.inference import (
    METADATA,
    HISTORY_COLUMNS,
)

from crickpredict.models import (
    PerformancePredictor,
    TARGETS,
    MODEL_FAMILIES,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
ARTIFACTS = ROOT / "artifacts"

PILOT_MATCH = "1359475"
PILOT_DATE = pd.Timestamp("2023-03-31")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestPerformancePredictor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.schema = json.loads(
            (DATA / "final_feature_schema.json").read_text()
        )

        cls.numeric = cls.schema["numeric_features"]

        cls.artifact_paths = [
            ARTIFACTS / "baseline_models"
            / f"{target}.joblib"
            for target in TARGETS
        ]

        cls.artifact_paths += [
            ARTIFACTS / "xgboost_benchmark"
            / f"{target}_{objective}.json"
            for target in TARGETS
            for objective in ["squarederror", "poisson"]
        ]

        cls.artifact_paths.append(
            ARTIFACTS / "xgboost_benchmark"
            / "xgboost_preprocessor.joblib"
        )

        cls.original_hashes = {
            path: digest(path)
            for path in cls.artifact_paths
        }

        def verify_artifacts():

            for path, expected in cls.original_hashes.items():

                if digest(path) != expected:
                    raise AssertionError(
                        f"Model artifact changed: {path}"
                    )

        cls.addClassCleanup(verify_artifacts)

        split = pd.read_parquet(
            DATA / "player_match_temporal_split.parquet",
            columns=["match_id", "split"]
        )

        train_ids = (
            split.loc[
                split["split"].eq("train"),
                "match_id"
            ].astype(str).unique().tolist()
        )

        history = pd.read_parquet(
            DATA / "player_match_stats.parquet",
            columns=HISTORY_COLUMNS,
            filters=[("match_id", "in", train_ids)]
        )

        history["match_date"] = pd.to_datetime(
            history["match_date"],
            errors="raise"
        )

        history = history.loc[
            history["match_date"].lt(PILOT_DATE)
        ].copy()

        cls.reference = pd.read_parquet(
            DATA / "player_match_feature_matrix.parquet",
            columns=cls.schema["feature_columns"],
            filters=[("match_id", "=", PILOT_MATCH)]
        )

        assert len(cls.reference) == 24

        cls.reference["match_date"] = pd.to_datetime(
            cls.reference["match_date"]
        )

        assert cls.reference["match_date"].eq(
            PILOT_DATE
        ).all()

        candidates = cls.reference[METADATA].copy()

        missing = [
            ("Chennai Super Kings",
             "Ajinkya Rahane", "29e95537"),

            ("Chennai Super Kings",
             "Nishant Sindhu", "3cea23da"),

            ("Chennai Super Kings",
             "Shaik Rasheed", "cbf58a86"),

            ("Chennai Super Kings",
             "Subhranshu Senapati", "0edcb652"),

            ("Gujarat Titans",
             "Jayant Yadav", "81049310"),

            ("Gujarat Titans",
             "Mohit Sharma", "759ac88f"),

            ("Gujarat Titans",
             "Abhinav Manohar", "0890552f"),

            ("Gujarat Titans",
             "Srikar Bharat", "44a89551"),
        ]

        additional = []

        for team, name, pid in missing:

            row = candidates.loc[
                candidates["team"].eq(team)
            ].iloc[0].to_dict()

            row["player_id"] = pid
            row["player_name"] = name

            additional.append(row)

        pool = pd.concat(
            [candidates, pd.DataFrame(additional)],
            ignore_index=True
        )

        assert len(pool) == 32
        assert pool["player_id"].is_unique

        cls.engine = InferenceFeatureEngine(
            history,
            cls.schema
        )

        cls.features = cls.engine.generate(pool)

        cls.predictor = PerformancePredictor(
            ARTIFACTS,
            cls.schema
        )

        cls.result = cls.predictor.predict(
            cls.features
        )

    def test_01_all_models_loaded(self):

        self.assertEqual(
            self.predictor.loaded_model_count, 27
        )

        self.assertEqual(
            len(self.predictor.prediction_columns), 27
        )

    def test_02_complete_candidate_coverage(self):

        self.assertEqual(len(self.result), 32)

        values = self.result[
            self.predictor.prediction_columns
        ]

        self.assertEqual(values.shape, (32, 27))
        self.assertEqual(values.size, 864)

        self.assertTrue(
            np.isfinite(values.to_numpy()).all()
        )

        self.assertTrue(
            values.ge(0).all().all()
        )

        print("\nComplete prediction coverage: 864 outputs")

    def test_03_independent_prediction_parity(self):

        reference = self.reference.copy()

        reference["match_year"] = (
            reference["match_date"].dt.year.astype("float64")
        )

        predictors = (
            self.numeric
            + ["match_year", "venue", "team", "opponent"]
        )

        raw = reference[predictors]

        xgb_preprocessor = joblib.load(
            ARTIFACTS / "xgboost_benchmark"
            / "xgboost_preprocessor.joblib"
        )

        xgb_encoded = np.asarray(
            xgb_preprocessor.transform(raw),
            dtype=np.float32
        )

        comparisons = 0

        for target in TARGETS:

            bundle = joblib.load(
                ARTIFACTS / "baseline_models"
                / f"{target}.joblib"
            )

            encoded = np.asarray(
                bundle["preprocessor"].transform(raw),
                dtype=np.float32
            )

            expected = np.maximum(
                bundle["model"].predict(encoded),
                0.0
            )

            actual = self.result.iloc[:24][
                f"{target}_hgb"
            ].to_numpy()

            np.testing.assert_array_equal(
                expected, actual
            )

            comparisons += len(expected)

            for objective in [
                "squarederror", "poisson"
            ]:

                model = XGBRegressor()

                model.load_model(str(
                    ARTIFACTS / "xgboost_benchmark"
                    / f"{target}_{objective}.json"
                ))

                expected = np.maximum(
                    model.predict(xgb_encoded),
                    0.0
                )

                actual = self.result.iloc[:24][
                    f"{target}_xgb_{objective}"
                ].to_numpy()

                np.testing.assert_array_equal(
                    expected, actual
                )

                comparisons += len(expected)

        self.assertEqual(comparisons, 648)

        print("\nIndependent prediction parity: 648/648")

    def test_04_previously_missing_candidates(self):

        output = self.result.iloc[24:][
            self.predictor.prediction_columns
        ]

        self.assertEqual(output.shape, (8, 27))
        self.assertEqual(output.size, 216)

        self.assertTrue(
            np.isfinite(output.to_numpy()).all()
        )

    def test_05_cold_start_predictions(self):

        mask = self.features[
            "history_matches_before"
        ].eq(0)

        self.assertEqual(int(mask.sum()), 5)

        outputs = self.result.loc[
            mask,
            self.predictor.prediction_columns
        ]

        self.assertEqual(outputs.size, 135)

        self.assertTrue(
            np.isfinite(outputs.to_numpy()).all()
        )

    def test_06_selective_prediction(self):

        predictor = PerformancePredictor(
            ARTIFACTS,
            self.schema,
            targets=[
                "target_batting_runs",
                "target_wickets"
            ],
            families=[
                "hgb",
                "xgb_poisson"
            ]
        )

        result = predictor.predict(self.features)

        self.assertEqual(
            predictor.loaded_model_count, 4
        )

        self.assertEqual(
            len(predictor.prediction_columns), 4
        )

        pd.testing.assert_frame_equal(
            result[predictor.prediction_columns],
            self.result[predictor.prediction_columns],
            check_exact=True
        )

    def test_07_repeat_prediction_consistency(self):

        repeated = self.predictor.predict(
            self.features
        )

        pd.testing.assert_frame_equal(
            self.result,
            repeated,
            check_exact=True
        )

    def test_08_candidate_order_preservation(self):

        reversed_features = self.features.iloc[::-1]

        result = self.predictor.predict(
            reversed_features
        )

        expected = self.result.iloc[::-1].reset_index(
            drop=True
        )

        pd.testing.assert_frame_equal(
            result,
            expected,
            check_exact=True
        )

    def test_09_input_not_mutated(self):

        features = self.features.copy(deep=True)
        before = features.copy(deep=True)

        self.predictor.predict(features)

        pd.testing.assert_frame_equal(
            features,
            before,
            check_exact=True
        )

    def test_10_duplicate_keys_rejected(self):

        duplicate = pd.concat([
            self.features.iloc[[0]],
            self.features.iloc[[0]]
        ], ignore_index=True)

        with self.assertRaises(ValueError):
            self.predictor.predict(duplicate)

    def test_11_missing_predictor_rejected(self):

        invalid = self.features.drop(
            columns=[self.numeric[0]]
        )

        with self.assertRaises(ValueError):
            self.predictor.predict(invalid)

    def test_12_target_input_rejected(self):

        invalid = self.features.copy()

        invalid["target_batting_runs"] = 100

        with self.assertRaises(ValueError):
            self.predictor.predict(invalid)

    def test_13_infinite_feature_rejected(self):

        invalid = self.features.copy()

        invalid[self.numeric[0]] = (
            invalid[self.numeric[0]].astype(float)
        )

        invalid.loc[
            invalid.index[0],
            self.numeric[0]
        ] = np.inf

        with self.assertRaises(ValueError):
            self.predictor.predict(invalid)

    def test_14_unknown_categories_supported(self):

        features = self.features.iloc[[0]].copy()

        features["venue"] = "__synthetic_unseen_venue__"
        features["team"] = "__synthetic_unseen_team__"
        features["opponent"] = "__synthetic_unseen_opponent__"

        result = self.predictor.predict(features)

        values = result[
            self.predictor.prediction_columns
        ].to_numpy()

        self.assertEqual(values.shape, (1, 27))
        self.assertTrue(np.isfinite(values).all())

    def test_15_empty_batch_supported(self):

        result = self.predictor.predict(
            self.features.iloc[:0]
        )

        self.assertEqual(len(result), 0)

        self.assertEqual(
            list(result.columns),
            list(self.result.columns)
        )

    def test_16_invalid_model_selection_rejected(self):

        with self.assertRaises(ValueError):

            PerformancePredictor(
                ARTIFACTS,
                self.schema,
                families=["invalid_model"]
            )

        with self.assertRaises(ValueError):

            PerformancePredictor(
                ARTIFACTS,
                self.schema,
                targets=["invalid_target"]
            )

    def test_17_artifacts_unchanged(self):

        for path, expected in self.original_hashes.items():

            self.assertEqual(
                digest(path),
                expected,
                str(path)
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
