from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts" / "baseline_models"

pred = pd.read_parquet(
    ARTIFACTS / "validation_predictions.parquet"
)

matches = pd.read_parquet(BASE / "matches.parquet")

pred["match_id"] = pd.to_numeric(
    pred["match_id"], errors="raise"
).astype("int64")

matches["match_id"] = pd.to_numeric(
    matches["match_id"], errors="raise"
).astype("int64")

matches["match_date"] = pd.to_datetime(
    matches["match_date"], errors="raise"
)

if not pred["split"].eq("validation").all():
    raise SystemExit("Non-validation records found.")

pred = pred.merge(
    matches[["match_id", "match_date"]],
    on="match_id",
    how="left",
    validate="many_to_one"
)

if pred["match_date"].isna().any():
    raise SystemExit("Missing match dates.")

pred["year"] = pred["match_date"].dt.year

if set(pred["year"].unique()) != {2023, 2024}:
    raise SystemExit("Unexpected validation year coverage.")

TARGETS = [
    "target_batting_runs",
    "target_balls_faced",
    "target_fours",
    "target_sixes",
    "target_wickets",
    "target_bowling_runs",
    "target_legal_balls",
    "target_bowling_dot_balls",
    "target_catches",
]

BASELINES = [
    "global_mean",
    "recent_form",
    "hgb",
]


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return {
        "records": len(actual),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),
        "bias": float(np.mean(predicted - actual)),
        "actual_mean": float(actual.mean()),
        "prediction_mean": float(predicted.mean()),
        "zero_rate": float(np.mean(actual == 0)),
    }


print("\n========== VALIDATION SEASON ANALYSIS ==========")

print(
    "Validation records by year:",
    pred.groupby("year").size().to_dict()
)

rows = []

for year in [2023, 2024]:
    subset = pred[pred["year"] == year]

    for target in TARGETS:
        actual = subset[f"actual_{target}"]

        for baseline in BASELINES:
            prediction = subset[f"prediction_{target}_{baseline}"]

            metrics = calculate_metrics(actual, prediction)

            rows.append({
                "year": year,
                "target": target,
                "baseline": baseline,
                **metrics,
            })

results = pd.DataFrame(rows)

overall_rows = []

for target in TARGETS:
    actual = pred[f"actual_{target}"]

    for baseline in BASELINES:
        prediction = pred[f"prediction_{target}_{baseline}"]

        metrics = calculate_metrics(actual, prediction)

        overall_rows.append({
            "target": target,
            "baseline": baseline,
            **metrics,
        })

overall = pd.DataFrame(overall_rows)

print("\n========== MAE BY SEASON ==========")

for target in TARGETS:
    table = results[
        results["target"] == target
    ].pivot(
        index="year",
        columns="baseline",
        values="mae"
    )

    print(f"\n{target}")
    print(table.round(4).to_string())

print("\n========== HGB IMPROVEMENT OVER RECENT FORM ==========")

comparison_rows = []

for target in TARGETS:
    target_rows = overall[
        overall["target"] == target
    ].set_index("baseline")

    recent = target_rows.loc["recent_form"]
    hgb = target_rows.loc["hgb"]

    lift = (
        (recent["mae"] - hgb["mae"])
        / recent["mae"]
        * 100
    )

    comparison_rows.append({
        "target": target,
        "recent_mae": recent["mae"],
        "hgb_mae": hgb["mae"],
        "hgb_improvement_pct": lift,
        "recent_rmse": recent["rmse"],
        "hgb_rmse": hgb["rmse"],
    })

comparison = pd.DataFrame(comparison_rows)

print(
    comparison.round(4).to_string(index=False)
)

print("\n========== SEASON-WISE MODEL WINNERS ==========")

winner_rows = []

for target in TARGETS:
    for year in [2023, 2024]:
        subset = results[
            (results["target"] == target)
            & (results["year"] == year)
        ]

        winner = subset.loc[
            subset["mae"].idxmin()
        ]

        winner_rows.append({
            "target": target,
            "year": year,
            "best_baseline": winner["baseline"],
            "best_mae": winner["mae"],
        })

winners = pd.DataFrame(winner_rows)

print(winners.to_string(index=False))

print("\n========== SAVING VALIDATION ANALYSIS ==========")

ARTIFACTS.mkdir(parents=True, exist_ok=True)

results.to_csv(
    ARTIFACTS / "baseline_season_metrics.csv",
    index=False
)

comparison.to_csv(
    ARTIFACTS / "baseline_model_comparison.csv",
    index=False
)

winners.to_csv(
    ARTIFACTS / "baseline_season_winners.csv",
    index=False
)

report = {
    "status": "VALIDATION_ANALYSIS_COMPLETE",
    "validation_years": [2023, 2024],
    "test_labels_loaded": False,
    "hgb_improvement_over_recent_form": {
        row["target"]: float(row["hgb_improvement_pct"])
        for row in comparison_rows
    },
    "season_winners": winners.to_dict(orient="records"),
}

(ARTIFACTS / "validation_analysis_report.json").write_text(
    json.dumps(report, indent=2, default=str),
    encoding="utf-8"
)

print("Season metrics saved.")
print("Model comparison saved.")
print("Season winners saved.")
print("\nFINAL TEST LABELS WERE NOT READ.")
print("\nVALIDATION ANALYSIS COMPLETE")
