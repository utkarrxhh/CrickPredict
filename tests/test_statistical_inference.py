"""Read-only statistical prediction regression tests."""

from pathlib import Path
import hashlib
import json
import unittest

import numpy as np
import pandas as pd

from crickpredict.features import InferenceFeatureEngine
from crickpredict.features.inference import (
    METADATA,
    HISTORY_COLUMNS,
)

from crickpredict.models import PerformancePredictor

from crickpredict.models.statistical import (
    StatisticalPredictor,
    TARGETS,
    METHODS,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
ARTIFACTS = ROOT / "artifacts"
BASELINE = ARTIFACTS / "baseline_models"

KEYS = ["match_id", "player_id"]

PILOT_DATE = pd.Timestamp("2023-03-31")
PILOT_MATCH = "1359475"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestStatisticalPredictor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        paths = [
            BASELINE / "baseline_metrics.csv",
            BASELINE / "baseline_metadata.json",
            BASELINE / "validation_predictions.parquet",
            ROOT / "scripts/train_baseline_models.py",
        ]

        paths += [
            BASELINE / f"{target}.joblib"
            for target in TARGETS
        ]

        paths += [
            ARTIFACTS / "xgboost_benchmark"
            / f"{target}_{objective}.json"
            for target in TARGETS
            for objective in ["squarederror", "poisson"]
        ]

        paths.append(
            ARTIFACTS / "xgboost_benchmark"
            / "xgboost_preprocessor.joblib"
        )

        cls.hashes = {
            path: digest(path)
            for path in paths
        }

        def verify_protected_files():

            for path, expected in cls.hashes.items():

                if digest(path) != expected:
                    raise AssertionError(
                        f"Protected file changed: {path}"
                    )

        cls.addClassCleanup(verify_protected_files)

        cls.schema = json.loads(
            (DATA / "final_feature_schema.json").read_text()
        )

        cls.predictor = StatisticalPredictor(
            ARTIFACTS
        )

        reference_columns = [
            f"prediction_{target}_{method}"
            for target in TARGETS
            for method in METHODS
        ]

        # Read only saved predictions, never actual outcomes.
        cls.reference = pd.read_parquet(
            BASELINE / "validation_predictions.parquet",
            columns=KEYS + ["split"] + reference_columns
        )

        assert len(cls.reference) == 3467
        assert cls.reference["split"].eq("validation").all()

        for col in KEYS:
            cls.reference[col] = (
                cls.reference[col].astype("string")
            )

        assert not cls.reference.duplicated(KEYS).any()

        split = pd.read_parquet(
            DATA / "player_match_temporal_split.parquet",
            columns=KEYS + [
                "split",
                "fantasy_eligible_candidate"
            ]
        )

        for col in KEYS:
            split[col] = split[col].astype("string")

        eligible = split.loc[
            split["split"].eq("validation")
            & split["fantasy_eligible_candidate"].astype(bool),
            KEYS
        ]

        assert len(eligible) == 3467
        assert not eligible.duplicated(KEYS).any()

        alignment = cls.reference[KEYS].merge(
            eligible,
            on=KEYS,
            how="outer",
            validate="one_to_one",
            indicator=True
        )

        assert alignment["_merge"].eq("both").all()

        match_ids = (
            cls.reference["match_id"]
            .unique().tolist()
        )

        matrix = pd.read_parquet(
            DATA / "player_match_feature_matrix.parquet",
            columns=cls.schema["feature_columns"],
            filters=[("match_id", "in", match_ids)]
        )

        for col in KEYS:
            matrix[col] = matrix[col].astype("string")

        cls.validation_features = (
            cls.reference[KEYS].merge(
                matrix,
                on=KEYS,
                how="left",
                validate="one_to_one",
                indicator=True
            )
        )

        assert cls.validation_features[
            "_merge"
        ].eq("both").all()

        cls.validation_features = (
            cls.validation_features.drop(
                columns="_merge"
            )[cls.schema["feature_columns"]]
        )

        cls.validation_result = cls.predictor.predict(
            cls.validation_features
        )

        train_ids = (
            split.loc[
                split["split"].eq("train"),
                "match_id"
            ].unique().tolist()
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

        original = matrix.loc[
            matrix["match_id"].eq(PILOT_MATCH),
            METADATA
        ].copy()

        assert len(original) == 24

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

            row = original.loc[
                original["team"].eq(team)
            ].iloc[0].to_dict()

            row["player_id"] = pid
            row["player_name"] = name

            additional.append(row)

        pool = pd.concat(
            [original, pd.DataFrame(additional)],
            ignore_index=True
        )

        assert len(pool) == 32
        assert pool["player_id"].is_unique
        assert pool.groupby("team").size().eq(16).all()

        engine = InferenceFeatureEngine(
            history, cls.schema
        )

        cls.pilot_features = engine.generate(pool)

        cls.pilot_result = cls.predictor.predict(
            cls.pilot_features
        )

    def test_01_training_means(self):

        means = self.predictor.global_means

        self.assertEqual(len(means), 9)

        for target, value in means.items():

            self.assertTrue(np.isfinite(value))
            self.assertGreaterEqual(value, 0)

            expected = self.reference[
                f"prediction_{target}_global_mean"
            ].to_numpy(dtype=float)

            np.testing.assert_array_equal(
                expected,
                np.full(len(expected), value)
            )

    def test_02_global_mean_validation_parity(self):

        comparisons = 0

        for target in TARGETS:

            expected = self.reference[
                f"prediction_{target}_global_mean"
            ].to_numpy(dtype=float)

            actual = self.validation_result[
                f"{target}_global_mean"
            ].to_numpy(dtype=float)

            np.testing.assert_array_equal(
                expected, actual
            )

            comparisons += len(expected)

        self.assertEqual(comparisons, 31203)

        print("\nGlobal mean parity: 31,203/31,203")

    def test_03_recent_form_validation_parity(self):

        comparisons = 0

        for target in TARGETS:

            expected = self.reference[
                f"prediction_{target}_recent_form"
            ].to_numpy(dtype=float)

            actual = self.validation_result[
                f"{target}_recent_form"
            ].to_numpy(dtype=float)

            np.testing.assert_array_equal(
                expected, actual
            )

            comparisons += len(expected)

        self.assertEqual(comparisons, 31203)

        print("\nRecent-form parity: 31,203/31,203")

    def test_04_full_validation_output(self):

        values = self.validation_result[
            self.predictor.prediction_columns
        ].to_numpy()

        self.assertEqual(values.shape, (3467, 18))
        self.assertEqual(values.size, 62406)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values >= 0).all())

    def test_05_complete_pilot_coverage(self):

        values = self.pilot_result[
            self.predictor.prediction_columns
        ].to_numpy()

        self.assertEqual(values.shape, (32, 18))
        self.assertEqual(values.size, 576)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values >= 0).all())

        print("\nPilot statistical predictions: 576/576")

    def test_06_cold_start_fallback(self):

        mask = self.pilot_features[
            "history_matches_before"
        ].eq(0)

        self.assertEqual(int(mask.sum()), 5)

        for target, mean in (
            self.predictor.global_means.items()
        ):

            values = self.pilot_result.loc[
                mask, f"{target}_recent_form"
            ].to_numpy(dtype=float)

            np.testing.assert_array_equal(
                values,
                np.full(5, mean)
            )

    def test_07_direct_and_per_appearance_math(self):

        predictor = StatisticalPredictor(
            ARTIFACTS,
            targets=[
                "target_batting_runs",
                "target_wickets",
                "target_catches",
            ],
            methods=["recent_form"]
        )

        frame = pd.DataFrame({
            "match_id": ["synthetic"],
            "player_id": ["synthetic_player"],
            "runs_mean_last_5": [35.0],
            "wickets_last_5": [7],
            "catches_last_5": [0],
            "matches_in_last_5": [4],
        })

        result = predictor.predict(frame)

        self.assertEqual(
            result.iloc[0]["target_batting_runs_recent_form"],
            35.0
        )

        self.assertEqual(
            result.iloc[0]["target_wickets_recent_form"],
            1.75
        )

        self.assertEqual(
            result.iloc[0]["target_catches_recent_form"],
            0.0
        )

    def test_08_selective_prediction(self):

        predictor = StatisticalPredictor(
            ARTIFACTS,
            targets=[
                "target_batting_runs",
                "target_wickets"
            ],
            methods=["recent_form"]
        )

        result = predictor.predict(
            self.pilot_features
        )

        columns = predictor.prediction_columns

        self.assertEqual(len(columns), 2)

        pd.testing.assert_frame_equal(
            result[columns],
            self.pilot_result[columns],
            check_exact=True
        )

    def test_09_global_only_minimal_input(self):

        predictor = StatisticalPredictor(
            ARTIFACTS,
            targets=["target_catches"],
            methods=["global_mean"]
        )

        result = predictor.predict(
            self.pilot_features[KEYS]
        )

        self.assertEqual(len(result), 32)
        self.assertEqual(result.shape[1], 3)

    def test_10_candidate_order(self):

        result = self.predictor.predict(
            self.pilot_features.iloc[::-1]
        )

        pd.testing.assert_frame_equal(
            result,
            self.pilot_result.iloc[::-1].reset_index(
                drop=True
            ),
            check_exact=True
        )

    def test_11_input_immutability(self):

        frame = self.pilot_features.copy(deep=True)
        before = frame.copy(deep=True)

        self.predictor.predict(frame)

        pd.testing.assert_frame_equal(
            frame, before, check_exact=True
        )

    def test_12_duplicate_keys_rejected(self):

        frame = pd.concat([
            self.pilot_features.iloc[[0]],
            self.pilot_features.iloc[[0]]
        ], ignore_index=True)

        with self.assertRaises(ValueError):
            self.predictor.predict(frame)

    def test_13_missing_feature_rejected(self):

        frame = self.pilot_features.drop(
            columns="runs_mean_last_5"
        )

        with self.assertRaises(ValueError):
            self.predictor.predict(frame)

    def test_14_target_columns_rejected(self):

        frame = self.pilot_features.copy()

        frame["target_batting_runs"] = 100

        with self.assertRaises(ValueError):
            self.predictor.predict(frame)

    def test_15_invalid_appearances_rejected(self):

        for value in [-1, 6, 2.5, np.inf]:

            frame = self.pilot_features.iloc[[0]].copy()

            frame["matches_in_last_5"] = float(value)

            with self.assertRaises(ValueError):
                self.predictor.predict(frame)

    def test_16_missing_form_fallback(self):

        frame = self.pilot_features.iloc[[0]].copy()

        frame["runs_mean_last_5"] = np.nan

        result = self.predictor.predict(frame)

        self.assertEqual(
            result.iloc[0]["target_batting_runs_recent_form"],
            self.predictor.global_means["target_batting_runs"]
        )

    def test_17_empty_batch(self):

        result = self.predictor.predict(
            self.pilot_features.iloc[:0]
        )

        self.assertEqual(len(result), 0)

        self.assertEqual(
            list(result.columns),
            list(self.pilot_result.columns)
        )

    def test_18_invalid_selections(self):

        for kwargs in [
            {"targets": []},
            {"methods": []},
            {"targets": ["invalid_target"]},
            {"methods": ["invalid_method"]},
            {"methods": ["recent_form", "recent_form"]},
        ]:

            with self.assertRaises(ValueError):

                StatisticalPredictor(
                    ARTIFACTS, **kwargs
                )

    def test_19_combined_ml_statistical_outputs(self):

        ml_predictor = PerformancePredictor(
            ARTIFACTS,
            self.schema
        )

        ml = ml_predictor.predict(
            self.pilot_features
        )

        statistical = self.pilot_result[
            KEYS + self.predictor.prediction_columns
        ]

        combined = ml.merge(
            statistical,
            on=KEYS,
            how="inner",
            validate="one_to_one"
        )

        prediction_columns = (
            ml_predictor.prediction_columns
            + self.predictor.prediction_columns
        )

        self.assertEqual(len(prediction_columns), 45)

        self.assertEqual(
            len(set(prediction_columns)), 45
        )

        values = combined[
            prediction_columns
        ].to_numpy()

        self.assertEqual(values.shape, (32, 45))
        self.assertEqual(values.size, 1440)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values >= 0).all())

        print("\nCombined predictions: 1,440/1,440")

    def test_20_protected_files_unchanged(self):

        for path, expected in self.hashes.items():

            self.assertEqual(
                digest(path), expected, str(path)
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
