"""Fit and evaluate conditional fantasy-point experiments on development data."""

import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from crickpredict.fantasy.intelligence import (
    NON_BOWLER, PRIMARY, SCENARIOS, calibrated_quantiles, prepare_features, raw_predictions,
)
from crickpredict.features.inference import KEYS, calendar_dates
from crickpredict.models.predictor import PerformancePredictor
from scripts.infer_advanced_models_v2 import ExperimentalPredictor, encode
from scripts.persist_advanced_features_v2 import DATA, SCHEMA_NAME, digest
from scripts.train_advanced_models_v2 import (
    BASE, SEED, fit_model, fit_preprocessor, indexed, load_features, model_configurations,
    rank_inputs,
)

ROOT = DATA.parents[1]
ARTIFACTS = ROOT / "artifacts"
DESTINATION = ARTIFACTS / "fantasy_v1"
RULES = ROOT / "configs" / "dream11_t20_scoring_2026-12-04.json"
HGB = {
    "max_iter": 120, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 40,
    "l2_regularization": 2.0, "early_stopping": False, "random_state": SEED,
}
COMPONENTS = {
    "target_batting_runs": "points_batting_runs", "target_fours": "points_four_bonus",
    "target_sixes": "points_six_bonus", "target_wickets": "points_credited_wickets",
    "target_bowling_dot_balls": "points_dot_balls", "target_catches": "points_catches",
}
SCORE_FIELDS = [
    *COMPONENTS.values(), "points_batting_milestone", "points_duck_penalty_if_non_bowler",
    "points_strike_rate_if_non_bowler", "points_lbw_bowled_bonus", "points_maiden_overs",
    "points_economy_rate", "points_wicket_haul_highest_tier",
    "points_wicket_haul_cumulative_alternative", "points_three_catch_bonus", "points_stumpings",
    "points_runout_min", "points_runout_max_individual",
]
BONUS_FIELDS = [
    "lineup_bonus_candidate_points", "substitute_bonus_candidate_points",
    "lineup_bonus_included_in_historical_target", "substitute_bonus_included_in_historical_target",
]


def verify_scores(scored):
    if not np.isfinite(scored[[*SCORE_FIELDS, *SCENARIOS]].to_numpy(dtype=float)).all():
        raise ValueError("Eligible fantasy scores contain missing or nonfinite values")
    core = scored[[*COMPONENTS.values(), "points_batting_milestone", "points_lbw_bowled_bonus",
                   "points_maiden_overs", "points_economy_rate", "points_three_catch_bonus",
                   "points_stumpings"]].sum(axis=1)
    role = scored["points_duck_penalty_if_non_bowler"] + scored["points_strike_rate_if_non_bowler"]
    if not scored["points_runout_min"].le(scored["points_runout_max_individual"]).all():
        raise ValueError("Invalid run-out bounds")
    if not scored[BONUS_FIELDS[2:]].eq(False).all().all():
        raise ValueError("Historical outcomes unexpectedly include participation bonuses")
    for name in SCENARIOS:
        haul = ("points_wicket_haul_highest_tier" if "_highest_" in name
                else "points_wicket_haul_cumulative_alternative")
        runout = "points_runout_min" if name.endswith("_lower") else "points_runout_max_individual"
        expected = core + scored[haul] + scored[runout]
        if "_non_bowler_" in name:
            expected = expected + role
        if not scored[name].eq(expected).all():
            raise ValueError(f"Historical scoring components disagree with {name}")


def load_scores(data, features):
    allowed = sorted(features["match_id"].astype(int).unique())
    scope = pd.read_parquet(
        data / "match_temporal_split.parquet", columns=["match_id", "split"],
        filters=[("match_id", "in", allowed), ("split", "in", ["train", "validation"])],
    )
    if not allowed or not scope["match_id"].is_unique or set(scope["match_id"]) != set(allowed):
        raise ValueError("Fantasy scoring is restricted to original development matches")
    fields = [*KEYS, "match_date", "fantasy_eligible_candidate", *SCORE_FIELDS, *BONUS_FIELDS, *SCENARIOS]
    raw = pd.read_parquet(
        data / "player_match_fantasy_points.parquet", columns=fields,
        filters=[("match_id", "in", allowed)],
    )
    if not raw["match_id"].isin(allowed).all():
        raise ValueError("Fantasy outcomes outside requested match scope")
    eligibility = raw["fantasy_eligible_candidate"]
    if not pd.api.types.is_bool_dtype(eligibility) or eligibility.isna().any():
        raise ValueError("Invalid fantasy target eligibility flags")
    if raw.loc[~eligibility, list(SCENARIOS)].notna().any().any():
        raise ValueError("Unexpected fantasy targets for ineligible players")
    scored = indexed(raw.loc[eligibility].copy(), "Fantasy outcomes")
    keys = pd.MultiIndex.from_frame(features[KEYS])
    if not keys.is_unique or not scored.index.sort_values().equals(keys.sort_values()):
        raise ValueError("Fantasy target and eligible feature keys differ")
    scored = scored.loc[keys].reset_index()
    if not calendar_dates(scored["match_date"]).eq(calendar_dates(features["match_date"])).all():
        raise ValueError("Fantasy score dates differ from feature dates")
    scored["match_date"] = calendar_dates(scored["match_date"])
    verify_scores(scored)
    return scored


def statistical_form(history, candidates, training_mean):
    """Prior career mean and last-five-distinct-date mean, with training fallback."""
    if not np.isfinite(training_mean):
        raise ValueError("Fantasy baseline requires a finite training mean")
    ordered = history.sort_values("match_date")
    groups = {
        player: (dates, group[PRIMARY].to_numpy(dtype=float), np.unique(dates))
        for player, group in ordered.groupby("player_id", sort=False)
        for dates in [calendar_dates(group["match_date"]).to_numpy(dtype="datetime64[D]")]
    }
    career = np.full(len(candidates), training_mean)
    recent = career.copy()
    dates = calendar_dates(candidates["match_date"]).to_numpy(dtype="datetime64[D]")
    for row, (player, date) in enumerate(zip(candidates["player_id"], dates)):
        if player not in groups:
            continue
        prior_dates, points, distinct = groups[player]
        stop = prior_dates.searchsorted(date, side="left")
        if stop:
            end_date = distinct.searchsorted(date, side="left")
            start = prior_dates.searchsorted(distinct[max(0, end_date - 5)])
            career[row] = points[:stop].mean()
            recent[row] = points[start:stop].mean()
    return {"historical_mean": career, "recent_form": recent}


def fantasy_metrics(features, actual, predictions):
    y = np.asarray(actual, dtype=float)
    estimate = np.asarray(predictions, dtype=float)
    if y.shape != (len(features),) or estimate.shape != y.shape or not np.isfinite([y, estimate]).all():
        raise ValueError("Invalid fantasy evaluation outcomes or predictions")
    errors = estimate - y
    spearman = []
    for index, true_rank in rank_inputs(features, y):
        rank = pd.Series(estimate[index]).rank().to_numpy(copy=True)
        rank -= rank.mean()
        norm = np.linalg.norm(rank)
        if norm > 0:
            spearman.append(float(true_rank @ (rank / norm)))
    precisions, recalls, realized = [], [], []
    player_ids = features["player_id"].astype(str).to_numpy()
    for index in features.groupby("match_id", sort=False).indices.values():
        k = min(5, len(index))
        true_top = index[np.lexsort((player_ids[index], -y[index]))[:k]]
        predicted_top = index[np.lexsort((player_ids[index], -estimate[index]))[:k]]
        hits = np.intersect1d(true_top, predicted_top).size
        precisions.append(hits / len(predicted_top))
        recalls.append(hits / len(true_top))
        realized.append(float(y[predicted_top].mean()))
    return {
        "mae": float(np.abs(errors).mean()), "rmse": float(np.sqrt(np.square(errors).mean())),
        "bias": float(errors.mean()), "spearman": float(np.mean(spearman)) if spearman else None,
        "ranked_matches": len(spearman), "top5_precision": float(np.mean(precisions)),
        "top5_recall": float(np.mean(recalls)), "top5_realized_points": float(np.mean(realized)),
    }


def calibration_offsets(actual, predictions):
    residuals = np.asarray(actual, dtype=float) - np.asarray(predictions, dtype=float)
    return np.quantile(residuals, [0.1, 0.5, 0.9]).tolist()


def interval_metrics(actual, predictions, offsets):
    lower, median, upper = calibrated_quantiles(predictions, offsets).T
    return {
        "coverage": float(np.mean((actual >= lower) & (actual <= upper))),
        "average_width": float(np.mean(upper - lower)),
        "below_p10": float(np.mean(actual < lower)), "above_p90": float(np.mean(actual > upper)),
        "median_mae": float(np.mean(np.abs(actual - median))),
    }


def component_weights(rules):
    batting, bowling, fielding = (rules[name] for name in ("batting", "bowling", "fielding"))
    return dict(zip(COMPONENTS, [
        batting["run"], batting["boundary_bonus"], batting["six_bonus"],
        bowling["wicket_excluding_run_out"], bowling["dot_ball"], fielding["catch"],
    ]))


def linear_components(features, original, advanced, weights):
    first = original.predict(features)
    second = advanced.predict(features)
    expected_keys = features[KEYS].astype("string").reset_index(drop=True)
    for frame in (first, second):
        pd.testing.assert_frame_equal(frame[KEYS].reset_index(drop=True), expected_keys)
    v1 = {target: first[f"{target}_hgb"].to_numpy() for target in weights}
    mixed = {target: second[f"prediction_{target}"].to_numpy()
             if f"prediction_{target}" in second else v1[target] for target in weights}
    scores = {name: sum(weights[target] * estimates[target] for target in weights)
              for name, estimates in (("v1_components", v1), ("v1_v2_components", mixed))}
    return scores


def group_importance(model, preprocessor, prepared, actual, groups):
    original = raw_predictions(model, encode(preprocessor, prepared))
    baseline = np.abs(actual - original).mean()
    permutation = np.random.default_rng(SEED).permutation(len(prepared))
    results = {}
    for name, columns in groups.items():
        chosen = [column for column in columns if column in prepared]
        if chosen:
            changed = prepared.copy()
            changed[chosen] = prepared.iloc[permutation][chosen].to_numpy()
            estimate = raw_predictions(model, encode(preprocessor, changed))
            results[name] = float(np.abs(actual - estimate).mean() - baseline)
    return results


def scenario_summary(scores):
    primary = scores[PRIMARY]
    return {
        name: {
            "mean_actual_points": float(scores[name].mean()),
            "mean_difference_from_primary": float((scores[name] - primary).mean()),
            "rows_different_from_primary": int(scores[name].ne(primary).sum()),
            "negative_rows": int(scores[name].lt(0).sum()),
        } for name in SCENARIOS
    }


def scoring_contract(weights, rules):
    return {
        "rules_file": str(RULES.relative_to(ROOT)), "rules_sha256": digest(RULES),
        "rule_version": rules["retrieved_on"], "primary_scenario": PRIMARY,
        "fitted_scenarios": [PRIMARY, NON_BOWLER], "retained_historical_scenarios": list(SCENARIOS),
        "interpretation": "Historical current-rule-equivalent regular-play scenario. Official roles and lineups are unavailable.",
        "primary_role_treatment": "Bowler scoring scenario applied hypothetically to every row. Omit role-dependent duck and strike-rate points.",
        "alternate_role_treatment": "Separate non-bowler model includes duck and strike-rate adjustments. Caller explicitly chooses scenario.",
        "batting": "Runs, four/six bonuses and highest batting milestone.",
        "bowling": "Wickets, LBW/bowled, dot balls, maidens, economy and highest-tier haul; cumulative haul retained for sensitivity.",
        "fielding": "Catches, three-catch bonus and stumpings. Conservative run-out attribution is used in fitted targets.",
        "runout": "Individual upper bounds are sensitivity outcomes. They are non-additive across fielders in ambiguous events.",
        "bonuses": "Reconstructed starting-XI and activated substitute bonus candidates are tracked separately and excluded. No captain multipliers or super-over points.",
        "component_weights": weights,
        "component_exclusions": "Milestones, role adjustments, LBW/bowled bonus, maidens, economy, haul bonuses, stumpings, three-catch bonus, run-outs and lineup/substitute points.",
        "availability": "Conditional proxy trained on reconstructed eligible participants. Manual probabilities only. Rankings exclude unavailable candidates.",
    }


def run(data=DATA, destination=DESTINATION):
    started = perf_counter()
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    schema = json.loads((data / SCHEMA_NAME).read_text())
    configurations = model_configurations(schema)
    partitions = load_features(data, schema)
    training, validation = partitions["train"], partitions["2023"]
    train_scores = load_scores(data, training)
    validation_scores = load_scores(data, validation)
    dates = sorted(calendar_dates(validation["match_date"]).unique())
    calibration_start = dates[len(dates) * 2 // 3]
    selection_mask = calendar_dates(validation["match_date"]).lt(calibration_start).to_numpy()
    calibration_mask = ~selection_mask
    if not selection_mask.any() or not calibration_mask.any():
        raise ValueError("Empty 2023 selection or calibration block")

    train_y, validation_y = train_scores[PRIMARY].to_numpy(), validation_scores[PRIMARY].to_numpy()
    training_mean = float(train_y.mean())
    baseline_2023 = statistical_form(pd.concat([train_scores, validation_scores]), validation, training_mean)
    original_predictions = {}
    models = {}
    preprocessors = {}
    encoded_train = {}
    encoded_2023 = {}
    raw_2023 = {}
    numbers = {"V1": configurations["V1"], "V2": configurations["V2-Full"]}
    for group, numeric in numbers.items():
        prepared = prepare_features(training, numeric)
        preprocessors[group] = fit_preprocessor(prepared, numeric)
        encoded_train[group] = encode(preprocessors[group], prepared)
        raw_2023[group] = prepare_features(validation, numeric)
        encoded_2023[group] = encode(preprocessors[group], raw_2023[group])
        with threadpool_limits(limits=2, user_api="openmp"):
            hgb = HistGradientBoostingRegressor(**HGB).fit(encoded_train[group], train_y)
            xgb = fit_model(BASE, encoded_train[group], train_y)
        for family, model in (("hgb", hgb), ("xgb", xgb)):
            name = f"{family}_{group}"
            models[name] = model
            original_predictions[name] = raw_predictions(model, encoded_2023[group])

    all_2023 = baseline_2023 | original_predictions
    selection_scores = {
        name: fantasy_metrics(validation.loc[selection_mask], validation_y[selection_mask],
                              prediction[selection_mask])
        for name, prediction in all_2023.items()
    }
    selected = min(models, key=lambda name: (selection_scores[name]["mae"], selection_scores[name]["rmse"], name))
    family, group = selected.split("_")
    print(f"Selected {selected} on early 2023; calibrating on late 2023.", flush=True)
    with threadpool_limits(limits=2, user_api="openmp"):
        alternate_y = train_scores[NON_BOWLER].to_numpy()
        alternate = (HistGradientBoostingRegressor(**HGB).fit(encoded_train[group], alternate_y)
                     if family == "hgb" else fit_model(BASE, encoded_train[group], alternate_y))
    selected_models = {PRIMARY: models[selected], NON_BOWLER: alternate}

    calibration = {
        "method": "Add empirical P10/P50/P90 signed residual offsets to conditional point predictions.",
        "nominal_coverage": 0.8, "calibration_start": str(pd.Timestamp(calibration_start).date()),
        "scenarios": {},
    }
    importances = {}
    for scenario, model in selected_models.items():
        y = validation_scores[scenario].to_numpy()[calibration_mask]
        prediction = raw_predictions(model, encoded_2023[group][calibration_mask])
        offsets = calibration_offsets(y, prediction)
        calibration["scenarios"][scenario] = {"offsets": offsets, "rows": int(calibration_mask.sum())}
        importances[scenario] = group_importance(
            model, preprocessors[group], raw_2023[group].loc[calibration_mask], y,
            schema["feature_groups"] | {"context": ["match_year", "venue", "team", "opponent"]},
        )

    # All point-model and interval choices are fixed before reading 2024 outcomes.
    evaluation = partitions["2024"]
    evaluation_scores = load_scores(data, evaluation)
    actual = evaluation_scores[PRIMARY].to_numpy()
    figures = statistical_form(pd.concat([train_scores, validation_scores, evaluation_scores]), evaluation, training_mean)
    encoded_2024 = {
        name: encode(preprocessors[name], prepare_features(evaluation, numeric))
        for name, numeric in numbers.items()
    }
    for name, model in models.items():
        figures[name] = raw_predictions(model, encoded_2024[name.split("_")[1]])

    rules = json.loads(RULES.read_text())
    weights = component_weights(rules)
    v1_schema = json.loads((data / "final_feature_schema.json").read_text())
    v1 = PerformancePredictor(ARTIFACTS, v1_schema, targets=list(COMPONENTS), families="hgb")
    v2 = ExperimentalPredictor(ARTIFACTS / "v2_experiments")
    partial_2023 = linear_components(validation, v1, v2, weights)
    partial_2024 = linear_components(evaluation, v1, v2, weights)
    comparison = {
        "2023_early_selection": selection_scores,
        "2023_all_descriptive": {name: fantasy_metrics(validation, validation_y, prediction)
                                for name, prediction in (all_2023 | partial_2023).items()},
        "2024": {name: fantasy_metrics(evaluation, actual, prediction)
                 for name, prediction in (figures | partial_2024).items()},
    }
    partial_metrics = {}
    for year, (features, outcomes, estimates) in {
        "2023": (validation, validation_scores, partial_2023),
        "2024": (evaluation, evaluation_scores, partial_2024),
    }.items():
        partial_actual = outcomes[list(COMPONENTS.values())].sum(axis=1).to_numpy()
        partial_metrics[year] = {
            "actual_partial_points_as_share_of_primary_total": float(partial_actual.sum() / outcomes[PRIMARY].sum()),
            "mean_primary_points_omitted": float((outcomes[PRIMARY] - partial_actual).mean()),
            "metrics_against_partial_target": {
                name: fantasy_metrics(features, partial_actual, prediction) for name, prediction in estimates.items()
            },
        }
    scenario_results = {}
    for scenario, model in selected_models.items():
        prediction = raw_predictions(model, encoded_2024[group])
        observed = evaluation_scores[scenario].to_numpy()
        scenario_results[scenario] = {
            "point_metrics_2024": fantasy_metrics(evaluation, observed, prediction),
            "interval_metrics_2024": interval_metrics(observed, prediction, calibration["scenarios"][scenario]["offsets"]),
        }

    manifest = {
        "experiment": "fantasy_v1", "configuration_selected_on_early_2023": selected,
        "preprocessor": "preprocessor.joblib", "numeric_features": numbers[group], "models": {},
        "all_fixed_parameters": {"hgb": HGB, "xgb": BASE},
        "feature_matrix_sha256": schema["matrix_sha256"],
        "selection": "Lowest early-2023 MAE among four direct ML models, then RMSE. Late 2023 reserved for calibration.",
        "tie_handling": "Average ranks for Spearman. Top-five ties use ascending stable player ID for observed and predicted scores; macro-average across matches.",
        "baseline_history": "Eligible strictly earlier dates, including completed chronological validation matches. Training global mean for cold starts.",
        "explanations": "Global permutation MAE increase on late-2023 rows, grouped by feature source. Not a per-player attribution.",
    }
    report = {
        "selected_model": selected, "models_fitted": 5, "hyperparameter_trials": 0,
        "partitions": {name: {"rows": len(frame), "matches": frame["match_id"].nunique()}
                       for name, frame in partitions.items()},
        "early_2023_selection_rows": int(selection_mask.sum()),
        "late_2023_calibration_rows": int(calibration_mask.sum()),
        "eligibility_exclusions": 24538 - sum(len(frame) for frame in partitions.values()),
        "eligible_rows_missing_targets": 0, "comparison": comparison,
        "partial_component_benchmark": partial_metrics,
        "scenario_sensitivity": {
            "train": scenario_summary(train_scores), "2023": scenario_summary(validation_scores),
            "2024": scenario_summary(evaluation_scores),
        }, "fitted_scenarios": scenario_results,
    }
    with tempfile.TemporaryDirectory(prefix=".fantasy-staging-", dir=destination.parent) as directory:
        stage = Path(directory)
        for scenario, model in selected_models.items():
            name = "primary.joblib" if scenario == PRIMARY else "non_bowler.joblib"
            model_path = stage / name
            joblib.dump(model, model_path)
            probe = encoded_2024[group][:20]
            np.testing.assert_array_equal(raw_predictions(joblib.load(model_path), probe), raw_predictions(model, probe))
            manifest["models"][scenario] = {
                "artifact": name, "model_id": f"fantasy_v1_{selected}_{name.removesuffix('.joblib')}",
                "parameters": HGB if family == "hgb" else BASE,
                "importance_mae_increase": importances[scenario],
            }
        joblib.dump(preprocessors[group], stage / "preprocessor.joblib")
        report["execution_seconds"] = round(perf_counter() - started, 3)
        for name, content in (
            ("manifest", manifest), ("scoring_contract", scoring_contract(weights, rules)),
            ("uncertainty", calibration), ("evaluation", report),
        ):
            (stage / f"{name}.json").write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
        destination.mkdir()
        for file in stage.iterdir():
            os.link(file, destination / file.name)
    return report


if __name__ == "__main__":
    report = run()
    print(f"Completed {report['models_fitted']} fits in {report['execution_seconds']} seconds.")
