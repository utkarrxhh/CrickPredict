"""
CrickPredict exhaustive feature pipeline verifier.

Read-only independent verification of rolling features,
contextual features and the assembled feature matrix.

Historical eligibility:
roster_listed OR participated_regular.

This verifies numerical feature integrity, not prediction-time
candidate availability or absence of selection leakage.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

if not __debug__:
    raise RuntimeError("Run without Python optimization flags.")

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed"

KEYS = ["match_id", "player_id"]

METADATA = [
    "player_name", "match_date", "season",
    "venue", "team", "opponent"
]

RAW = [
    "batting_runs",
    "balls_faced",
    "is_out",
    "wickets_credited",
    "bowling_runs_conceded",
    "legal_balls_bowled",
    "catches",
    "stumpings",
    "fours",
    "sixes",
    "bowling_dot_balls",
    "run_out_involvements",
    "maiden_overs_candidate",
    "dismissed_for_duck"
]

FLAGS = [
    "roster_listed",
    "participated_regular",
    "has_batted",
    "has_bowled",
    "is_out",
    "dismissed_for_duck"
]


def load(name):
    frame = pd.read_parquet(DATA / name)

    assert frame.columns.is_unique, name
    assert frame[KEYS].notna().all().all(), name
    assert not frame.duplicated(KEYS).any(), name

    return frame


def align(frame, index, name):
    frame = frame.set_index(KEYS)

    assert len(frame) == len(index), name
    assert set(frame.index) == set(index), name

    return frame.reindex(index)


def ratio(a, b, multiplier=1):
    return a / b * multiplier if b > 0 else np.nan


def rolling_features(prior, prior_dates, current_date):

    r, b, o, w, br, lb, c, st, f, s, d, ro, m, duck = (
        prior.sum(axis=0)
    )

    result = {
        "history_matches_before": len(prior),
        "days_since_previous_appearance": (
            int(
                (current_date - prior_dates[-1])
                / np.timedelta64(1, "D")
            )
            if len(prior) else np.nan
        ),
        "career_runs_before": r,
        "career_balls_faced_before": b,
        "career_dismissals_before": o,
        "career_batting_average_before": ratio(r, o),
        "career_strike_rate_before": ratio(r, b, 100),
        "career_wickets_before": w,
        "career_bowling_runs_before": br,
        "career_legal_balls_before": lb,
        "career_bowling_average_before": ratio(br, w),
        "career_bowling_economy_before": ratio(br, lb, 6),
        "career_catches_before": c,
        "career_stumpings_before": st
    }

    for n in (5, 10, 15):

        last = prior[-n:]

        r, b, o, w, br, lb, c, st, f, s, d, ro, m, duck = (
            last.sum(axis=0)
        )

        runs = last[:, 0]

        values = {
            "matches_in": len(last),
            "runs_sum": r,
            "runs_mean": runs.mean() if len(last) else np.nan,
            "runs_median": (
                np.median(runs) if len(last) else np.nan
            ),
            "runs_std": (
                runs.std(ddof=0) if len(last) > 1 else np.nan
            ),
            "balls_faced": b,
            "strike_rate": ratio(r, b, 100),
            "dismissals": o,
            "batting_average": ratio(r, o),
            "fours": f,
            "sixes": s,
            "wickets": w,
            "bowling_runs": br,
            "legal_balls_bowled": lb,
            "bowling_economy": ratio(br, lb, 6),
            "bowling_average": ratio(br, w),
            "bowling_strike_rate": ratio(lb, w),
            "dot_balls": d,
            "catches": c,
            "stumpings": st,
            "run_out_involvements": ro,
            "maiden_overs_candidate": m
        }

        result.update({
            f"{name}_last_{n}": value
            for name, value in values.items()
        })

    return result


def contextual_batting(history, prefix):

    last5 = history[-5:]
    last10 = history[-10:]

    r5, b5, o5, d5 = last5[:, [0, 1, 2, 13]].sum(axis=0)
    r10, b10, o10, d10 = last10[:, [0, 1, 2, 13]].sum(axis=0)

    return {
        f"{prefix}_matches_before": len(history),
        f"{prefix}_runs_mean_last5": (
            last5[:, 0].mean() if len(last5) else np.nan
        ),
        f"{prefix}_runs_mean_last10": (
            last10[:, 0].mean() if len(last10) else np.nan
        ),
        f"{prefix}_strike_rate_last5": ratio(r5, b5, 100),
        f"{prefix}_strike_rate_last10": ratio(r10, b10, 100),
        f"{prefix}_average_last5": ratio(r5, o5),
        f"{prefix}_average_last10": ratio(r10, o10),
        f"{prefix}_ducks_last10": d10,
        f"{prefix}_runs_career": history[:, 0].sum()
    }


def contextual_bowling(history, prefix):

    last5 = history[-5:]
    last10 = history[-10:]

    w5, r5, b5, d5 = last5[:, [3, 4, 5, 10]].sum(axis=0)
    w10, r10, b10, d10 = last10[:, [3, 4, 5, 10]].sum(axis=0)

    return {
        f"{prefix}_matches_before": len(history),
        f"{prefix}_wickets_last5": w5,
        f"{prefix}_wickets_last10": w10,
        f"{prefix}_economy_last5": ratio(r5, b5, 6),
        f"{prefix}_economy_last10": ratio(r10, b10, 6),
        f"{prefix}_dot_ball_rate_last10": ratio(d10, b10, 100),
        f"{prefix}_wickets_career": history[:, 3].sum()
    }


def verify_values(expected, actual, name):

    assert expected.index.equals(actual.index), name
    assert set(expected.columns) == set(actual.columns), name

    for column in expected.columns:

        wanted = expected[column].to_numpy()
        found = actual[column].to_numpy()

        if pd.api.types.is_integer_dtype(expected[column]):

            assert pd.api.types.is_integer_dtype(
                actual[column]
            ), column

            equal = wanted == found

        else:

            assert pd.api.types.is_float_dtype(
                actual[column]
            ), column

            equal = np.isclose(
                wanted,
                found,
                rtol=1e-9,
                atol=1e-8,
                equal_nan=True
            )

        if not equal.all():

            i = int(np.flatnonzero(~equal)[0])

            raise AssertionError(
                f"{name}: {column}, "
                f"key={expected.index[i]}, "
                f"expected={wanted[i]}, actual={found[i]}"
            )

    print(
        f"{name}: PASSED "
        f"({expected.shape[1]} features, "
        f"{expected.size:,} comparisons)"
    )


def main():

    print("========== FULL FEATURE PIPELINE AUDIT ==========")

    source = load("player_match_stats.parquet")
    rolling = load("player_match_features.parquet")
    context = load("player_match_context_features.parquet")
    matrix = load("player_match_feature_matrix.parquet")

    schema = json.loads(
        (DATA / "final_feature_schema.json").read_text()
    )

    source["match_date"] = pd.to_datetime(
        source["match_date"], errors="raise"
    ).astype("datetime64[ns]")

    assert source["match_date"].notna().all()

    assert source["match_date"].eq(
        source["match_date"].dt.normalize()
    ).all(), "Expected calendar dates without time components"

    for column in FLAGS:
        assert pd.api.types.is_bool_dtype(source[column]), column
        assert source[column].notna().all(), column

    for column in RAW:
        assert source[column].notna().all(), column

        assert (
            pd.api.types.is_integer_dtype(source[column])
            or pd.api.types.is_bool_dtype(source[column])
        ), column

    source = source.sort_values(
        ["player_id", "match_date", "match_id"]
    ).set_index(KEYS)

    rolling = align(rolling, source.index, "Rolling")
    context = align(context, source.index, "Context")
    matrix = align(matrix, source.index, "Matrix")

    print("Complete player-match key alignment: PASSED")

    rolling_metadata = rolling[METADATA].copy()

    rolling_metadata["match_date"] = pd.to_datetime(
        rolling_metadata["match_date"], errors="raise"
    ).astype("datetime64[ns]")

    pd.testing.assert_frame_equal(
        source[METADATA],
        rolling_metadata,
        check_dtype=False,
        check_exact=True
    )

    print("Source metadata alignment: PASSED")

    rolling_rows = []
    context_rows = []

    print("Recomputing all historical features...")

    for pid, group in source.groupby(
        level="player_id", sort=False
    ):

        dates = group["match_date"].to_numpy()

        eligible = (
            group["roster_listed"]
            | group["participated_regular"]
        ).to_numpy(dtype=bool)

        batted = group["has_batted"].to_numpy(dtype=bool)
        bowled = group["has_bowled"].to_numpy(dtype=bool)

        data = group[RAW].to_numpy(dtype=np.int64)

        venues = pd.factorize(group["venue"])[0]
        opponents = pd.factorize(group["opponent"])[0]

        for i, current_date in enumerate(dates):

            prior = eligible & (dates < current_date)

            rolling_rows.append(
                rolling_features(
                    data[prior],
                    dates[prior],
                    current_date
                )
            )

            venue_mask = (
                prior
                & (venues == venues[i])
                & (venues[i] >= 0)
            )

            opponent_mask = (
                prior
                & (opponents == opponents[i])
                & (opponents[i] >= 0)
            )

            result = {}

            result.update(
                contextual_batting(
                    data[venue_mask & batted],
                    "venue_batting"
                )
            )

            result.update(
                contextual_bowling(
                    data[venue_mask & bowled],
                    "venue_bowling"
                )
            )

            result.update(
                contextual_batting(
                    data[opponent_mask & batted],
                    "opponent_batting"
                )
            )

            result.update(
                contextual_bowling(
                    data[opponent_mask & bowled],
                    "opponent_bowling"
                )
            )

            context_rows.append(result)

    expected_rolling = pd.DataFrame(
        rolling_rows,
        index=source.index
    )

    expected_context = pd.DataFrame(
        context_rows,
        index=source.index
    )

    assert len(expected_rolling.columns) == 80
    assert len(expected_context.columns) == 32

    rolling_columns = [
        c for c in rolling.columns
        if c not in METADATA
    ]

    context_columns = list(context.columns)

    verify_values(
        expected_rolling,
        rolling[rolling_columns],
        "Rolling features"
    )

    verify_values(
        expected_context,
        context,
        "Contextual features"
    )

    numeric = rolling_columns + context_columns

    assert len(numeric) == 112
    assert len(set(numeric)) == 112

    assert set(matrix.columns) == (
        set(METADATA) | set(numeric)
    )

    assert len(matrix.columns) + len(KEYS) == 120

    assert len(schema["numeric_features"]) == 112
    assert set(schema["numeric_features"]) == set(numeric)

    assert set(schema["categorical_candidates"]) == {
        "season", "venue", "team", "opponent"
    }

    assert not any(
        c.startswith("target_")
        for c in matrix.columns
    )

    pd.testing.assert_frame_equal(
        matrix[rolling.columns],
        rolling,
        check_exact=True
    )

    pd.testing.assert_frame_equal(
        matrix[context_columns],
        context,
        check_exact=True
    )

    print("Final matrix schema: PASSED")
    print("Exact component/matrix equality: PASSED")

    values = matrix[numeric].to_numpy(dtype=np.float64)

    assert not np.isinf(values).any()

    print("Infinite values: 0")
    print("Missing values:", int(np.isnan(values).sum()))

    print("\n========== FULL PIPELINE AUDIT SUCCESSFUL ==========")
    print("Matches:", source.index.get_level_values("match_id").nunique())
    print("Players:", source.index.get_level_values("player_id").nunique())
    print("Player-match records:", len(source))
    print("Rolling features:", len(rolling_columns))
    print("Contextual features:", len(context_columns))
    print("Total historical features:", len(numeric))
    print("Independent feature comparisons:", values.size)
    print("Exact matrix comparisons:", values.size)
    print("Same-day and future records excluded in recomputation.")
    print("Prediction-time candidate selection is a separate audit.")
    print("No target files read.")
    print("No project files modified.")


if __name__ == "__main__":
    main()
