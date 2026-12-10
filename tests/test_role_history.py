"""Historical role reconstruction tests.

Real-data tests load training and validation matches only.
No test writes reconstructed datasets or trains models.
"""

from pathlib import Path
import hashlib
import unittest

import numpy as np
import pandas as pd

from crickpredict.features.role_history import (
    RoleHistoryBuilder,
    DELIVERY_COLUMNS,
    INNINGS_COLUMNS,
    STATS_COLUMNS,
    ROLE_COLUMNS,
    KEYS,
)


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed"


def digest(path):

    h = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            h.update(chunk)

    return h.hexdigest()


class TestSyntheticRoleHistory(unittest.TestCase):

    def setUp(self):

        self.builder = RoleHistoryBuilder(
            allowed_match_ids=["synthetic"]
        )

        # A and B open.
        # C enters, followed by D.
        # A returns without being assigned a new entry.
        # One illegal delivery is included.
        # A separate super over must be ignored.

        records = [
            [1, 1, 0, "A", "B", "X", True],
            [1, 2, 0, "B", "A", "X", False],
            [1, 3, 0, "C", "B", "X", True],
            [1, 4, 6, "D", "B", "Y", True],
            [1, 5, 15, "A", "D", "X", True],
            [2, 1, 0, "A", "B", "X", True],
        ]

        self.deliveries = pd.DataFrame(
            records,
            columns=[
                "innings_number",
                "delivery_sequence",
                "over_number",
                "batter_id",
                "non_striker_id",
                "bowler_id",
                "legal_delivery"
            ]
        )

        self.deliveries["match_id"] = "synthetic"

        self.innings = pd.DataFrame({
            "match_id": [
                "synthetic", "synthetic"
            ],
            "innings_number": [1, 2],
            "super_over": [False, True],
        })

        rows = []

        for player in [
            "A", "B", "C", "D", "X", "Y", "Z"
        ]:

            row = {
                col: 0
                for col in STATS_COLUMNS
            }

            row.update({
                "match_id": "synthetic",
                "player_id": player,
                "player_name": player,
                "match_date": "2023-01-01",
                "season": "2023",
                "venue": "Synthetic venue",
                "team": (
                    "Team A"
                    if player in "ABCDZ"
                    else "Team B"
                ),
                "opponent": (
                    "Team B"
                    if player in "ABCDZ"
                    else "Team A"
                ),
                "roster_listed": True,
                "participated_regular":
                    player != "Z",
                "has_batted":
                    player in "ABCD",
                "has_bowled":
                    player in "XY",
                "legal_balls_bowled":
                    3 if player == "X"
                    else 1 if player == "Y"
                    else 0,
            })

            rows.append(row)

        self.stats = pd.DataFrame(
            rows,
            columns=STATS_COLUMNS
        )

    def build(self):

        return self.builder.build(
            self.deliveries,
            self.innings,
            self.stats
        ).set_index("player_id")

    def test_01_opening_pair_midpoint(self):

        result = self.build()

        for player in ["A", "B"]:

            self.assertEqual(
                result.loc[
                    player,
                    "observed_batting_position"
                ],
                1.5
            )

            self.assertTrue(
                result.loc[
                    player, "observed_opening"
                ]
            )

    def test_02_returning_batter_position(self):

        result = self.build()

        self.assertEqual(
            result.loc[
                "A", "observed_batting_entries"
            ],
            1
        )

        self.assertEqual(
            result.loc[
                "C", "observed_batting_position"
            ],
            3.0
        )

        self.assertEqual(
            result.loc[
                "D", "observed_batting_position"
            ],
            4.0
        )

    def test_03_non_batter_missing_position(self):

        result = self.build()

        self.assertTrue(
            np.isnan(
                result.loc[
                    "Z", "observed_batting_position"
                ]
            )
        )

        self.assertEqual(
            result.loc[
                "Z", "observed_batting_entries"
            ],
            0
        )

        self.assertFalse(
            result.loc["Z", "observed_opening"]
        )

    def test_04_legal_ball_counting(self):

        result = self.build()

        self.assertEqual(
            result.loc[
                "X", "observed_bowling_deliveries"
            ],
            4
        )

        self.assertEqual(
            result.loc[
                "X", "reconstructed_legal_balls"
            ],
            3
        )

    def test_05_over_band_boundaries(self):

        result = self.build()

        self.assertEqual(
            result.loc["X", "early_legal_balls"], 2
        )

        self.assertEqual(
            result.loc["X", "late_legal_balls"], 1
        )

        self.assertEqual(
            result.loc["Y", "middle_legal_balls"], 1
        )

    def test_06_bowling_share_math(self):

        result = self.build()

        self.assertAlmostEqual(
            result.loc["X", "early_bowling_share"],
            2 / 3
        )

        self.assertAlmostEqual(
            result.loc["X", "late_bowling_share"],
            1 / 3
        )

        self.assertTrue(
            np.isnan(
                result.loc["Z", "early_bowling_share"]
            )
        )

    def test_07_super_over_exclusion(self):

        self.build()

        diagnostics = self.builder.diagnostics

        self.assertEqual(
            diagnostics[
                "super_over_deliveries_excluded"
            ],
            1
        )

        self.assertEqual(
            diagnostics["regular_deliveries"], 5
        )

    def test_08_historical_eligibility(self):

        result = self.build()

        # A listed player without a recorded event
        # still satisfies the existing eligibility rule.

        self.assertTrue(
            result.loc["Z", "history_eligible"]
        )

    def test_09_scope_rejection(self):

        invalid = self.deliveries.copy()

        invalid.loc[0, "match_id"] = (
            "forbidden_match"
        )

        with self.assertRaises(ValueError):

            self.builder.build(
                invalid,
                self.innings,
                self.stats
            )

    def test_10_duplicate_delivery_rejection(self):

        invalid = pd.concat(
            [
                self.deliveries,
                self.deliveries.iloc[[0]]
            ],
            ignore_index=True
        )

        with self.assertRaises(ValueError):

            self.builder.build(
                invalid,
                self.innings,
                self.stats
            )

    def test_11_workload_mismatch_rejection(self):

        invalid = self.stats.copy()

        invalid.loc[
            invalid["player_id"].eq("X"),
            "legal_balls_bowled"
        ] = 99

        with self.assertRaises(ValueError):

            self.builder.build(
                self.deliveries,
                self.innings,
                invalid
            )

    def test_12_missing_innings_rejection(self):

        invalid = self.innings.iloc[:0]

        with self.assertRaises(ValueError):

            self.builder.build(
                self.deliveries,
                invalid,
                self.stats
            )

    def test_13_missing_identity_rejection(self):

        invalid = self.deliveries.copy()

        invalid.loc[0, "batter_id"] = None

        with self.assertRaises(ValueError):

            self.builder.build(
                invalid,
                self.innings,
                self.stats
            )

    def test_14_input_immutability(self):

        originals = [
            frame.copy(deep=True)
            for frame in [
                self.deliveries,
                self.innings,
                self.stats
            ]
        ]

        self.build()

        for before, after in zip(
            originals,
            [
                self.deliveries,
                self.innings,
                self.stats
            ]
        ):

            pd.testing.assert_frame_equal(
                before, after, check_exact=True
            )

    def test_15_candidate_order_preservation(self):

        result = self.builder.build(
            self.deliveries,
            self.innings,
            self.stats.iloc[::-1]
        )

        self.assertEqual(
            result["player_id"].tolist(),
            self.stats.iloc[::-1][
                "player_id"
            ].tolist()
        )

    def test_16_simultaneous_entry_ambiguity(self):

        # C and D first appear together.
        # They share observed positions 3 and 4.

        deliveries = self.deliveries.copy()

        deliveries.loc[
            2, "non_striker_id"
        ] = "D"

        result = self.builder.build(
            deliveries,
            self.innings,
            self.stats
        ).set_index("player_id")

        for player in ["C", "D"]:

            self.assertEqual(
                result.loc[
                    player,
                    "observed_batting_position"
                ],
                3.5
            )

            self.assertTrue(
                result.loc[
                    player,
                    "batting_entry_ambiguous"
                ]
            )

    def test_17_output_schema(self):

        result = self.builder.build(
            self.deliveries,
            self.innings,
            self.stats
        )

        self.assertEqual(
            list(result.columns),
            STATS_COLUMNS + ROLE_COLUMNS
        )

        self.assertFalse(
            result.duplicated(KEYS).any()
        )


class TestHistoricalRoleHistory(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        names = [
            "match_temporal_split.parquet",
            "deliveries.parquet",
            "innings.parquet",
            "matches.parquet",
            "wickets.parquet",
            "player_match_stats.parquet",
        ]

        cls.hashes = {
            BASE / name: digest(BASE / name)
            for name in names
        }

        def verify_protected_sources():

            for path, expected in cls.hashes.items():

                if digest(path) != expected:

                    raise AssertionError(
                        f"Source modified: {path}"
                    )

        cls.addClassCleanup(
            verify_protected_sources
        )

        split = pd.read_parquet(
            BASE / "match_temporal_split.parquet",
            columns=[
                "match_id",
                "match_date",
                "split"
            ]
        )

        split["match_id"] = (
            split["match_id"].astype(str)
        )

        assert split["match_id"].is_unique

        cls.allowed = split.loc[
            split["split"].isin(
                ["train", "validation"]
            ),
            "match_id"
        ].tolist()

        cls.holdout = set(
            split.loc[
                split["split"].eq("test"),
                "match_id"
            ]
        )

        assert len(cls.allowed) == 1095
        assert len(cls.holdout) == 148

        assert not (
            set(cls.allowed) & cls.holdout
        )

        def load(name, columns):

            frame = pd.read_parquet(
                BASE / name,
                columns=columns,
                filters=[
                    (
                        "match_id",
                        "in",
                        cls.allowed
                    )
                ]
            )

            frame["match_id"] = (
                frame["match_id"].astype(str)
            )

            assert set(
                frame["match_id"]
            ) <= set(cls.allowed)

            assert not (
                set(frame["match_id"])
                & cls.holdout
            )

            return frame

        cls.deliveries = load(
            "deliveries.parquet",
            DELIVERY_COLUMNS
        )

        cls.innings = load(
            "innings.parquet",
            INNINGS_COLUMNS
        )

        cls.stats = load(
            "player_match_stats.parquet",
            STATS_COLUMNS
        )

        cls.builder = RoleHistoryBuilder(
            allowed_match_ids=cls.allowed
        )

        cls.result = cls.builder.build(
            cls.deliveries,
            cls.innings,
            cls.stats
        )

        cls.report = cls.builder.diagnostics

    def test_18_full_temporal_scope(self):

        self.assertEqual(
            len(self.result), 24538
        )

        self.assertEqual(
            self.result["match_id"].nunique(),
            1095
        )

        self.assertFalse(
            set(self.result["match_id"])
            & self.holdout
        )

        self.assertFalse(
            self.result.duplicated(KEYS).any()
        )

    def test_19_delivery_counts(self):

        self.assertEqual(
            self.report["input_deliveries"],
            260920
        )

        self.assertEqual(
            self.report["regular_deliveries"],
            260759
        )

        self.assertEqual(
            self.report[
                "super_over_deliveries_excluded"
            ],
            161
        )

    def test_20_opening_pair_coverage(self):

        self.assertEqual(
            self.report["opening_pairs"],
            2187
        )

        self.assertEqual(
            self.report[
                "observed_batting_entries"
            ],
            16842
        )

        self.assertEqual(
            int(
                self.result[
                    "observed_batting_entries"
                ].sum()
            ),
            16842
        )

    def test_21_exact_workload_parity(self):

        np.testing.assert_array_equal(
            self.result[
                "reconstructed_legal_balls"
            ].to_numpy(),
            self.result[
                "legal_balls_bowled"
            ].to_numpy()
        )

        self.assertEqual(
            self.report[
                "bowling_workload_comparisons"
            ],
            24538
        )

        self.assertEqual(
            self.report[
                "bowling_workload_mismatches"
            ],
            0
        )

        print(
            "\nHistorical workload parity: 24,538/24,538"
        )

    def test_22_over_band_conservation(self):

        expected = {
            "early_legal_balls": 78649,
            "middle_legal_balls": 116070,
            "late_legal_balls": 56575,
        }

        for col, total in expected.items():

            self.assertEqual(
                int(self.result[col].sum()),
                total
            )

        np.testing.assert_array_equal(
            self.result[
                list(expected)
            ].sum(axis=1).to_numpy(),
            self.result[
                "legal_balls_bowled"
            ].to_numpy()
        )

        self.assertEqual(
            sum(expected.values()),
            251294
        )

    def test_23_batting_position_integrity(self):

        observed = self.result[
            "observed_batting_entries"
        ].gt(0)

        positions = self.result.loc[
            observed,
            "observed_batting_position"
        ]

        self.assertTrue(
            positions.between(1.5, 11).all()
        )

        self.assertTrue(
            self.result.loc[
                ~observed,
                "observed_batting_position"
            ].isna().all()
        )

    def test_24_bowling_share_conservation(self):

        shares = self.result[
            [
                "early_bowling_share",
                "middle_bowling_share",
                "late_bowling_share"
            ]
        ]

        mask = self.result[
            "reconstructed_legal_balls"
        ].gt(0)

        np.testing.assert_allclose(
            shares.loc[mask].sum(
                axis=1
            ).to_numpy(),
            np.ones(int(mask.sum())),
            rtol=0,
            atol=1e-12
        )

        self.assertTrue(
            shares.loc[
                ~mask
            ].isna().all().all()
        )

    def test_25_existing_statistics_preserved(self):

        expected = self.stats.copy()

        expected["match_date"] = (
            pd.to_datetime(expected["match_date"])
        )

        for col in KEYS:

            expected[col] = (
                expected[col].astype("string")
            )

        pd.testing.assert_frame_equal(
            self.result[STATS_COLUMNS],
            expected[STATS_COLUMNS].reset_index(
                drop=True
            ),
            check_exact=True,
            check_dtype=False
        )

    def test_26_history_eligibility_parity(self):

        expected = (
            self.result["roster_listed"]
            | self.result["participated_regular"]
        )

        np.testing.assert_array_equal(
            self.result["history_eligible"],
            expected
        )

    def test_27_diagnostics_and_source_integrity(self):

        for path, expected in self.hashes.items():

            self.assertEqual(
                digest(path),
                expected,
                str(path)
            )

        print("\nHistorical reconstruction diagnostics:")

        for key, value in sorted(
            self.report.items()
        ):

            print(f"  {key}: {value}")

        print(
            "  final_holdout_rows_loaded: 0"
        )

        print(
            "  original_source_files_unchanged: 6"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
