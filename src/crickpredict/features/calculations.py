"""Verified historical feature calculations.

Extracted from scripts/verify_full_feature_pipeline.py.
Source SHA256: 69f7b81302ea53f0d04eec447797fa7a530b964581a10f99c3cd57dc4ba16ee9
Mathematical definitions preserved without modification.
"""

import numpy as np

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
