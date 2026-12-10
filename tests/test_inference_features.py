"""Read-only inference feature regression tests."""

from pathlib import Path
import json
import unittest

import numpy as np
import pandas as pd

from crickpredict.features import InferenceFeatureEngine
from crickpredict.features.inference import (
    METADATA,
    RAW_COLUMNS,
    HISTORY_COLUMNS,
    FLAGS,
)


BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data/processed"

PILOT_DATE = pd.Timestamp("2023-03-31")
PILOT_MATCH = "1359475"


class TestInferenceFeatures(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.schema = json.loads(
            (DATA / "final_feature_schema.json").read_text()
        )

        cls.numeric = cls.schema["numeric_features"]

        history = pd.read_parquet(
            DATA / "player_match_stats.parquet",
            columns=HISTORY_COLUMNS
        )

        history["match_date"] = pd.to_datetime(
            history["match_date"], errors="raise"
        )

        # Do not retain performance records from the pilot
        # date or later for the historical parity tests.
        cls.history = history.loc[
            history["match_date"].lt(PILOT_DATE)
        ].copy()

        del history

        matrix = pd.read_parquet(
            DATA / "player_match_feature_matrix.parquet",
            filters=[("match_id", "=", PILOT_MATCH)]
        )

        assert len(matrix) == 24

        cls.expected = matrix.copy()

        cls.candidates = matrix[METADATA].copy()

        cls.engine = InferenceFeatureEngine(
            cls.history, cls.schema
        )

    def test_01_schema(self):

        result = self.engine.generate(
            self.candidates
        )

        self.assertEqual(result.shape, (24, 120))

        self.assertEqual(
            list(result.columns),
            self.schema["feature_columns"]
        )

        self.assertEqual(len(self.numeric), 112)

        self.assertFalse(np.isinf(
            result[self.numeric].to_numpy(dtype=float)
        ).any())

    def test_02_historical_feature_parity(self):

        result = self.engine.generate(
            self.candidates
        )

        np.testing.assert_allclose(
            result[self.numeric].to_numpy(dtype=float),
            self.expected[self.numeric].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-8,
            equal_nan=True
        )

        print("\nPilot numerical parity: 2,688 comparisons PASSED")

    def test_03_complete_32_candidate_pool(self):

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

            template = self.candidates.loc[
                self.candidates["team"].eq(team)
            ].iloc[0].to_dict()

            template["player_id"] = pid
            template["player_name"] = name

            additional.append(template)

        pool = pd.concat([
            self.candidates,
            pd.DataFrame(additional)
        ], ignore_index=True)

        result = self.engine.generate(pool)

        self.assertEqual(result.shape, (32, 120))
        self.assertEqual(result["player_id"].nunique(), 32)

        self.assertTrue(
            result.groupby("team").size().eq(16).all()
        )

        missing_ids = {row[2] for row in missing}

        new_rows = result.loc[
            result["player_id"].isin(missing_ids)
        ]

        self.assertEqual(len(new_rows), 8)

        cold = result.loc[
            result["history_matches_before"].eq(0)
        ]

        self.assertEqual(len(cold), 5)

        self.assertTrue(
            cold["career_runs_before"].eq(0).all()
        )

        self.assertTrue(
            cold["career_wickets_before"].eq(0).all()
        )

        self.assertTrue(
            cold["career_batting_average_before"]
            .isna().all()
        )

        self.assertTrue(
            cold["days_since_previous_appearance"]
            .isna().all()
        )

        expected_counts = {
            "29e95537": 160,
            "3cea23da": 0,
            "cbf58a86": 0,
            "0edcb652": 0,
            "81049310": 20,
            "759ac88f": 86,
            "0890552f": 8,
            "44a89551": 10,
        }

        actual_counts = (
            new_rows.set_index("player_id")
            ["history_matches_before"]
            .to_dict()
        )

        self.assertEqual(
            actual_counts, expected_counts
        )

        print("\nComplete provisional pool: 32/32 generated")
        print("Previously missing candidates: 8/8 generated")
        print("Cold-start candidates: 5/5 supported")

    def test_04_same_day_and_future_isolation(self):

        candidate = self.candidates.iloc[[0]].copy()

        pid = candidate.iloc[0]["player_id"]

        template = self.history.iloc[0].copy()

        template["player_id"] = pid
        template["venue"] = candidate.iloc[0]["venue"]
        template["opponent"] = candidate.iloc[0]["opponent"]

        for col in FLAGS:
            template[col] = True

        # Synthetic contamination, never actual match outcomes.
        for col in RAW_COLUMNS:
            if col not in FLAGS:
                template[col] = 999999

        same_day = template.copy()
        same_day["match_id"] = "__synthetic_same_day__"
        same_day["match_date"] = PILOT_DATE

        future = template.copy()
        future["match_id"] = "__synthetic_future__"
        future["match_date"] = (
            PILOT_DATE + pd.Timedelta(days=1)
        )

        augmented = pd.concat([
            self.history,
            pd.DataFrame([same_day, future])
        ], ignore_index=True)

        # Preserve validated original dtypes.
        for col in self.history.columns:
            augmented[col] = augmented[col].astype(
                self.history[col].dtype
            )

        contaminated_engine = InferenceFeatureEngine(
            augmented, self.schema
        )

        baseline = self.engine.generate(candidate)

        observed = contaminated_engine.generate(
            candidate
        )

        pd.testing.assert_frame_equal(
            baseline,
            observed,
            check_exact=True
        )

    def test_05_completely_unseen_player(self):

        candidate = self.candidates.iloc[[0]].copy()

        candidate["player_id"] = "__synthetic_unseen__"

        candidate["player_name"] = "Synthetic Unseen Player"

        result = self.engine.generate(candidate)

        self.assertEqual(result.shape, (1, 120))

        self.assertEqual(
            result.iloc[0]["history_matches_before"],
            0
        )

        self.assertEqual(
            result.iloc[0]["career_runs_before"],
            0
        )

        self.assertTrue(pd.isna(
            result.iloc[0]["career_strike_rate_before"]
        ))

    def test_06_duplicate_candidate_rejected(self):

        duplicate = pd.concat([
            self.candidates.iloc[[0]],
            self.candidates.iloc[[0]]
        ], ignore_index=True)

        with self.assertRaises(ValueError):
            self.engine.generate(duplicate)

    def test_07_invalid_date_rejected(self):

        candidate = self.candidates.iloc[[0]].copy()

        candidate["match_date"] = (
            PILOT_DATE + pd.Timedelta(hours=12)
        )

        with self.assertRaises(ValueError):
            self.engine.generate(candidate)

    def test_08_target_input_rejected(self):

        candidate = self.candidates.iloc[[0]].copy()

        candidate["target_batting_runs"] = 100

        with self.assertRaises(ValueError):
            self.engine.generate(candidate)

    def test_09_candidate_input_not_mutated(self):

        candidate = self.candidates.copy(deep=True)
        before = candidate.copy(deep=True)

        self.engine.generate(candidate)

        pd.testing.assert_frame_equal(
            candidate, before, check_exact=True
        )

    def test_10_empty_candidate_batch(self):

        result = self.engine.generate(
            self.candidates.iloc[:0]
        )

        self.assertEqual(result.shape, (0, 120))

    def test_11_prior_date_record_is_used(self):

        candidate = self.candidates.iloc[[0]].copy()

        candidate["player_id"] = "__synthetic_prior__"

        row = self.history.iloc[[0]].copy()

        row["player_id"] = "__synthetic_prior__"
        row["match_id"] = "__synthetic_prior_match__"
        row["match_date"] = PILOT_DATE - pd.Timedelta(days=1)

        row["roster_listed"] = True
        row["participated_regular"] = True
        row["batting_runs"] = 42

        augmented = pd.concat(
            [self.history, row],
            ignore_index=True
        )

        engine = InferenceFeatureEngine(
            augmented, self.schema
        )

        result = engine.generate(candidate)

        self.assertEqual(
            result.iloc[0]["history_matches_before"], 1
        )

        self.assertEqual(
            result.iloc[0]["career_runs_before"], 42
        )

        self.assertEqual(
            result.iloc[0]["days_since_previous_appearance"],
            1
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
