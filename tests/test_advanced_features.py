from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crickpredict.features.advanced import AdvancedFeatureEngine, FIELDS, FLAGS
from crickpredict.features.inference import KEYS, METADATA


@pytest.fixture
def history():
    records = []
    for match, date in (("old", "2024-01-01"), ("prior", "2024-01-31"),
                        ("same", "2024-02-01"), ("future", "2024-03-01")):
        records.append({
            **dict.fromkeys(FIELDS, 0), **dict.fromkeys(FLAGS, False),
            "match_id": match, "match_date": date, "player_id": "a",
            "roster_listed": True, "participated_regular": True,
            "observed_batting_entries": 1, "observed_batting_position": 1.5,
            "observed_opening": True, "batting_entry_ambiguous": True,
            "observed_top4": 1.0, "batting_runs": 10, "balls_faced": 10,
        })
    frame = pd.DataFrame(records)
    frame.loc[1, ["batting_runs", "balls_faced", "observed_batting_position",
                  "observed_top4"]] = [40, 20, 4.5, np.nan]
    frame.loc[1, "observed_opening"] = False
    frame.loc[1, ["observed_bowling_deliveries", "reconstructed_legal_balls",
                  "early_legal_balls", "late_legal_balls", "bowling_runs_conceded",
                  "wickets_credited", "bowling_dot_balls"]] = [8, 6, 2, 4, 12, 1, 3]
    return frame


def candidates(players=("a",), date="2024-02-01"):
    return pd.DataFrame([
        dict(zip(METADATA, ["upcoming", player, player, date, "2024", "V", "T", "O"]))
        for player in players
    ])


@pytest.mark.parametrize("match", ["same", "future"])
def test_temporal_isolation(history, match):
    pool = candidates()
    baseline = AdvancedFeatureEngine(history).generate(pool)
    changed = history.copy()
    changed.loc[changed["match_id"].eq(match), FIELDS] = 999
    removed = history.loc[history["match_id"].ne(match)]
    for variant in (changed, removed):
        pd.testing.assert_frame_equal(baseline, AdvancedFeatureEngine(variant).generate(pool))
    assert baseline.loc[0, "v2_eligible_matches"] == 2


def test_expected_values_and_missing_denominators(history):
    result = AdvancedFeatureEngine(history).generate(candidates()).iloc[0]
    expected = {
        "v2_entry_position_mean": 3, "v2_opening_rate_given_entry": 0.5,
        "v2_top4_rate_given_resolved_entry": 1, "v2_nonopening_entry_tie_rate": 1,
        "v2_bowling_appearance_rate": 0.5, "v2_legal_balls_per_eligible_match": 3,
        "v2_legal_balls_per_bowling_match": 6, "v2_early_legal_ball_share": 1/3,
        "v2_middle_legal_ball_share": 0, "v2_late_legal_ball_share": 2/3,
        "v2_late_band_use_rate_given_bowling": 1,
        "v2_ew_runs_per_batting_match_30d": 30,
        "v2_ew_batting_strike_rate_30d": 180,
        "v2_ew_bowling_economy_120d": 12, "v2_ew_bowling_dot_ball_rate_120d": 0.5,
        "v2_days_since_bowling": 1, "v2_batting_only_rate": 0.5,
        "v2_both_disciplines_rate": 0.5, "v2_neither_discipline_rate": 0,
    }
    for name, value in expected.items():
        assert result[name] == pytest.approx(value), name
    assert np.isnan(result["v2_legal_balls_std_given_bowling"])

    first = AdvancedFeatureEngine(history).generate(candidates(date="2024-01-02")).iloc[0]
    assert first["v2_bowling_appearance_rate"] == 0
    assert first["v2_legal_balls_per_eligible_match"] == 0
    for name in ("v2_late_legal_ball_share", "v2_ew_bowling_economy_30d",
                 "v2_entry_position_std", "v2_nonopening_entry_tie_rate"):
        assert np.isnan(first[name])


def test_illegal_only_bowling_and_zero_balls_faced(history):
    one = history.iloc[[0]].copy()
    one.loc[0, ["observed_bowling_deliveries", "bowling_runs_conceded",
                "balls_faced", "batting_runs"]] = [1, 1, 0, 0]
    row = AdvancedFeatureEngine(one).generate(candidates()).iloc[0]
    assert row["v2_legal_balls_per_bowling_match"] == 0
    assert row["v2_bowling_appearance_rate"] == 1
    assert row["v2_ew_wickets_per_bowling_match_30d"] == 0
    for name in ("v2_early_legal_ball_share", "v2_ew_bowling_economy_30d",
                 "v2_ew_batting_strike_rate_30d", "v2_ew_bowling_dot_ball_rate_30d"):
        assert np.isnan(row[name])


def test_recent_dates_include_all_matches_on_window_boundary(history):
    rows = pd.concat([history.iloc[[0]]] * 7, ignore_index=True)
    rows["match_id"] = [str(i) for i in range(len(rows))]
    rows["match_date"] = ["2024-01-01", "2024-01-02", "2024-01-02",
                          "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06"]
    rows.loc[[0, 1], "observed_batting_entries"] = 0
    rows.loc[[0, 1], "observed_batting_position"] = np.nan
    rows.loc[[0, 1], ["observed_opening", "batting_entry_ambiguous"]] = False
    result = AdvancedFeatureEngine(rows).generate(candidates()).iloc[0]
    assert result["v2_batting_appearance_rate"] == pytest.approx(5/7)
    assert result["v2_batting_appearance_rate_last5_dates"] == pytest.approx(5/6)


def test_cold_start_eligibility_order_and_immutability(history):
    history.loc[0, ["roster_listed", "participated_regular"]] = False
    history.loc[1, "roster_listed"] = False
    pool = candidates(("new", "a", "another"))
    pool.index = [8, 2, 8]
    before_history, before_pool = history.copy(), pool.copy()
    engine = AdvancedFeatureEngine(history)
    result = engine.generate(pool)
    assert result["player_id"].tolist() == ["new", "a", "another"]
    assert result["v2_eligible_matches"].tolist() == [0, 1, 0]
    assert result.loc[[0, 2], list(engine.numeric_features)].drop(
        columns="v2_eligible_matches"
    ).isna().all().all()
    assert engine.generate(pool.iloc[:0]).shape == (0, 56)
    pd.testing.assert_frame_equal(history, before_history)
    pd.testing.assert_frame_equal(pool, before_pool)


def test_duplicate_keys_rejected(history):
    with pytest.raises(ValueError, match="duplicate keys"):
        AdvancedFeatureEngine(pd.concat([history, history.iloc[:1]]))
    engine = AdvancedFeatureEngine(history)
    with pytest.raises(ValueError, match="duplicate keys"):
        engine.generate(candidates(("a", "a")))


def test_original_matrix_compatibility_and_input_artifacts(history):
    data = Path(__file__).resolve().parents[1] / "data" / "processed"
    import json
    from hashlib import sha256

    artifacts = [data / "final_feature_schema.json", data / "player_match_feature_matrix.parquet"]
    # Inspect opaque file metadata for the mixed-split Parquet artifact.
    def signature():
        return (
            sha256(artifacts[0].read_bytes()).digest(),
            (artifacts[1].stat().st_size, artifacts[1].stat().st_mtime_ns),
        )

    before = signature()
    try:
        schema = json.loads(artifacts[0].read_text())
        original = pd.read_parquet(
            artifacts[1], columns=schema["feature_columns"],
            filters=[("match_id", "=", "1359475")],
        ).iloc[::-1].reset_index(drop=True)
        pristine = original.copy()
        advanced = AdvancedFeatureEngine(history).generate(original)
        pd.testing.assert_frame_equal(advanced[KEYS], original[KEYS].astype("string"))
        feature_names = list(AdvancedFeatureEngine.numeric_features)
        assert len(set(feature_names)) == 48
        assert not set(original.columns) & set(feature_names)
        combined = pd.concat([original, advanced[feature_names]], axis=1)
        assert combined.shape == (24, 168)
        pd.testing.assert_frame_equal(combined[original.columns], pristine, check_exact=True)
        pd.testing.assert_frame_equal(original, pristine, check_exact=True)
    finally:
        assert signature() == before
