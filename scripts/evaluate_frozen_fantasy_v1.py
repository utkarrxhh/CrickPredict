"""Freeze a protocol before reading holdout outcomes and evaluate by calendar day."""

import argparse
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits
import xgboost

from crickpredict.fantasy.intelligence import (
    NON_BOWLER, PRIMARY, calibrated_quantiles, prepare_features, raw_predictions,
)
from crickpredict.features.advanced import AdvancedFeatureEngine
from crickpredict.features.inference import HISTORY_COLUMNS, KEYS, METADATA, InferenceFeatureEngine, calendar_dates
from crickpredict.features.role_history import DELIVERY_COLUMNS, INNINGS_COLUMNS, STATS_COLUMNS, RoleHistoryBuilder
from crickpredict.models.predictor import PerformancePredictor
from scripts.persist_advanced_features_v2 import digest
from scripts.train_fantasy_intelligence import COMPONENTS, fantasy_metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
FANTASY = ARTIFACTS / "fantasy_v1"
OUT = ARTIFACTS / "final_evaluation_v1"
SCENARIOS = (PRIMARY, NON_BOWLER)
METHODS = ("direct_v2", "historical_mean", "recent_form", "v1_hgb_partial")
BOOTSTRAPS = 2000
SEED = 42
SOURCE_NAMES = (
    "match_temporal_split", "player_match_temporal_split", "player_match_feature_matrix",
    "player_match_stats", "deliveries", "innings", "player_match_fantasy_points",
)


def read_json(path):
    return json.loads(path.read_text())


def write_new(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def stat_signature(path):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def freeze():
    config = read_json(FANTASY / "manifest.json")
    original = read_json(DATA / "final_feature_schema.json")
    advanced = read_json(DATA / "advanced_feature_schema_v2.json")
    scoring = read_json(FANTASY / "scoring_contract.json")
    artifacts = [
        *[FANTASY / name for name in (
            "manifest.json", "primary.joblib", "non_bowler.joblib", "preprocessor.joblib",
            "scoring_contract.json", "uncertainty.json",
        )],
        DATA / "final_feature_schema.json", DATA / "advanced_feature_schema_v2.json",
        ROOT / scoring["rules_file"],
        *[ARTIFACTS / "baseline_models" / f"{name}.joblib" for name in COMPONENTS],
        *[ROOT / name for name in (
            "scripts/evaluate_frozen_fantasy_v1.py", "scripts/train_fantasy_intelligence.py",
            "src/crickpredict/features/inference.py", "src/crickpredict/features/calculations.py",
            "src/crickpredict/features/role_history.py", "src/crickpredict/features/advanced.py",
            "src/crickpredict/fantasy/intelligence.py", "src/crickpredict/models/predictor.py",
            "src/crickpredict/models/preprocessing.py",
        )],
    ]
    manifest = {
        "version": "final_evaluation_v1",
        "selected_models": config["models"],
        "preprocessor": str((FANTASY / config["preprocessor"]).relative_to(ROOT)),
        "feature_definitions": {
            "original_order": original["numeric_features"],
            "model_order": config["numeric_features"], "groups": advanced["feature_groups"],
            "advanced_temporal_rules": advanced["temporal_rules"],
            "advanced_missing_value_semantics": advanced["missing_value_semantics"],
            "other_predictors": ["match_year", "venue", "team", "opponent"],
        },
        "scoring_contract": scoring,
        "calibration": read_json(FANTASY / "uncertainty.json"),
        "eligibility": "Original retrospectively reconstructed fantasy_eligible_candidate per match; official pre-match pools, roles, credits and substitute nominations unavailable.",
        "temporal_policy": "Predict all matches on each calendar date as one batch from development and previously completed holdout dates. Read current score and performance rows only after the whole date is predicted. No training, calibration or selection updates.",
        "expected_scope": {"development_matches": 1095, "holdout_matches": 148, "years": [2025, 2026]},
        "baseline_methods": {
            "historical_mean": "Expanding player mean for the same scenario; training-only global mean for missing history.",
            "recent_form": "Last five distinct historical dates for the same scenario; training-only global mean for missing history.",
            "v1_hgb_partial": "Saved V1 HistGradientBoosting count models with linear points for runs, fours, sixes, wickets, dots and catches; omit uncovered terms.",
            "random_ranking": "Exact random ranking expectation per match: k/n top-five overlap fraction, mean realized candidate points, zero expected Spearman for nonconstant actuals.",
        },
        "metrics": ["MAE", "RMSE", "signed mean bias", "mean within-match Spearman",
                    "top-five precision and recall", "realized mean points for top-five",
                    "conditional interval coverage and width"],
        "ranking": "Spearman uses average ranks and skips constant vectors. Top-five breaks ties by ascending player ID, with k=min(5,pool size).",
        "experience_bins": ["0", "1–10", "11–40", "41+"],
        "confidence_intervals": {"method": "Percentile match-cluster bootstrap, paired across methods",
                                 "draws": BOOTSTRAPS, "seed": SEED, "level": 0.95},
        "artifact_sha256": {str(path.relative_to(ROOT)): digest(path) for path in artifacts},
        "source_stat_fingerprints": {name: stat_signature(DATA / f"{name}.parquet") for name in SOURCE_NAMES},
        "source_fingerprint_scope": "File size and modification time recorded without reading mixed-split outcome content.",
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    OUT.mkdir()
    write_new(OUT / "manifest.json", manifest)
    return manifest


def assert_frozen(manifest):
    if manifest["version"] != "final_evaluation_v1":
        raise ValueError("Unexpected evaluation version")
    for name, expected in manifest["artifact_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen artifact changed: {name}")
    for name, expected in manifest["source_stat_fingerprints"].items():
        if stat_signature(DATA / f"{name}.parquet") != expected:
            raise ValueError(f"Evaluation source changed: {name}")


def read_scope(name, columns, ids, numeric_key=False):
    requested = set(map(str, ids))
    if not requested:
        raise ValueError("Empty read scope")
    filters = sorted(map(int, requested)) if numeric_key else sorted(requested)
    frame = pd.read_parquet(DATA / f"{name}.parquet", columns=list(dict.fromkeys(["match_id", *columns])),
                            filters=[("match_id", "in", filters)])
    frame["match_id"] = frame["match_id"].astype("string")
    if not set(frame["match_id"]) <= requested:
        raise ValueError(f"{name} returned unexpected matches")
    return frame


def raw_observations(ids):
    stats = read_scope("player_match_stats", [*HISTORY_COLUMNS, *STATS_COLUMNS], ids)
    deliveries = read_scope("deliveries", DELIVERY_COLUMNS, ids)
    innings = read_scope("innings", INNINGS_COLUMNS, ids)
    role = RoleHistoryBuilder(ids).build(deliveries, innings, stats)
    return stats, role


def read_scores(ids):
    outcomes = read_scope("player_match_fantasy_points",
                          ["player_id", "match_date", "fantasy_eligible_candidate",
                           *SCENARIOS, *COMPONENTS.values()], ids, numeric_key=True)
    outcomes = outcomes.loc[outcomes["fantasy_eligible_candidate"]].copy()
    outcomes["player_id"] = outcomes["player_id"].astype("string")
    outcomes["match_date"] = calendar_dates(outcomes["match_date"])
    if outcomes.duplicated(KEYS).any() or not np.isfinite(
        outcomes[[*SCENARIOS, *COMPONENTS.values()]].to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid eligible fantasy score rows")
    return outcomes


class FormHistory:
    """Accumulate one dated score block at a time for both scenario baselines."""

    def __init__(self, initial, training_ids):
        self.players = defaultdict(lambda: (np.zeros(2), 0, deque(maxlen=5)))
        scores = initial.loc[initial["match_id"].isin(training_ids), list(SCENARIOS)]
        self.training_mean = scores.mean().to_numpy(dtype=float)
        if not np.isfinite(self.training_mean).all():
            raise ValueError("Invalid fantasy baseline training mean")
        self.latest = None
        for day, group in initial.groupby("match_date", sort=True):
            self.update(day, group)

    def update(self, day, current):
        if self.latest is not None and day <= self.latest:
            raise ValueError("Historical blocks must be strictly chronological")
        if not calendar_dates(current["match_date"]).eq(day).all():
            raise ValueError("Score dates do not match the completed block")
        for player, group in current.groupby("player_id", sort=False):
            total, count, recent = self.players[player]
            values = group[list(SCENARIOS)].to_numpy(dtype=float)
            newest = values.sum(axis=0)
            recent.append((newest, len(values)))
            self.players[player] = (total + newest, count + len(values), recent)
        self.latest = day

    def predict(self, players, day):
        if self.latest is not None and day <= self.latest:
            raise ValueError("Same-day or future history in baseline")
        career = np.tile(self.training_mean, (len(players), 1))
        recent = career.copy()
        for index, player in enumerate(players):
            if player in self.players:
                total, count, past = self.players[player]
                career[index] = total / count
                recent[index] = sum(values for values, _ in past) / sum(rows for _, rows in past)
        return career, recent


def predict_day(features, models, preprocessor, component_model, weights, offsets, form, day, numeric):
    prepared = prepare_features(features, numeric)
    encoded = np.asarray(preprocessor.transform(prepared), dtype=np.float32)
    career, recent = form.predict(features["player_id"], day)
    components = component_model.predict(features)
    pd.testing.assert_frame_equal(components[KEYS].astype("string"), features[KEYS].astype("string"))
    partial = sum(weights[name] * components[f"{name}_hgb"].to_numpy() for name in weights)
    parts = []
    for index, scenario in enumerate(SCENARIOS):
        values = raw_predictions(models[scenario], encoded)
        evaluated = features[[*KEYS, "match_date", "history_matches_before"]].copy()
        evaluated["scenario"] = scenario
        evaluated["direct_v2"] = values
        evaluated["historical_mean"] = career[:, index]
        evaluated["recent_form"] = recent[:, index]
        evaluated["v1_hgb_partial"] = partial
        evaluated[["p10", "p50", "p90"]] = calibrated_quantiles(values, offsets[scenario])
        parts.append(evaluated)
    return pd.concat(parts, ignore_index=True)


def predictions_before_outcomes(days, predict, read, advance):
    """Process whole dates in order. Current scores are loaded only after prediction."""
    previous = None
    for day, candidates in days:
        if previous is not None and day <= previous:
            raise ValueError("Walk-forward dates are not strictly increasing")
        if not calendar_dates(candidates["match_date"]).eq(day).all():
            raise ValueError("Candidate dates do not match the batch")
        predictions = predict(day, candidates)
        if not calendar_dates(predictions["match_date"]).eq(day).all():
            raise ValueError("Prediction dates do not match the batch")
        if predictions.duplicated([*KEYS, "scenario"]).any():
            raise ValueError("Duplicate predictions within a scenario")
        ids = candidates["match_id"].unique()
        outcomes = read(ids)
        keys = pd.MultiIndex.from_frame(candidates[KEYS])
        labels = pd.MultiIndex.from_frame(outcomes[KEYS])
        if not keys.is_unique or not keys.sort_values().equals(labels.sort_values()):
            raise ValueError("Eligible candidate and outcome keys are not identical")
        if not outcomes["match_date"].eq(day).all():
            raise ValueError("Outcome dates differ from predictions")
        actual = outcomes.melt(id_vars=KEYS, value_vars=SCENARIOS, var_name="scenario", value_name="actual")
        merged = predictions.merge(actual, on=[*KEYS, "scenario"], validate="one_to_one")
        if len(merged) != 2 * len(candidates):
            raise ValueError("Prediction and outcome coverage differ")
        advance(day, ids, outcomes)
        yield day, merged, outcomes
        previous = day


def random_summary(frame):
    values = []
    for _, match in frame.groupby("match_id", sort=False):
        values.append((min(5, len(match)) / len(match), match["actual"].mean()))
    return {"top5_precision": float(np.mean([value[0] for value in values])),
            "top5_recall": float(np.mean([value[0] for value in values])),
            "top5_realized_points": float(np.mean([value[1] for value in values])),
            "spearman": 0.0 if frame.groupby("match_id")["actual"].nunique().gt(1).any() else None}


def point_summary(frame):
    actual = frame["actual"].to_numpy()
    methods = {name: fantasy_metrics(frame, actual, frame[name].to_numpy()) for name in METHODS}
    methods["random_ranking"] = random_summary(frame)
    methods["direct_v2"]["interval_coverage"] = float(frame["actual"].between(frame["p10"], frame["p90"]).mean())
    methods["direct_v2"]["interval_width"] = float((frame["p90"] - frame["p10"]).mean())
    methods["direct_v2"]["median_mae"] = float((frame["actual"] - frame["p50"]).abs().mean())
    return methods


def match_bootstrap(frame):
    groups = [match for _, match in frame.groupby("match_id", sort=True)]
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(groups), size=(BOOTSTRAPS, len(groups)))
    counts = np.asarray([len(group) for group in groups])
    weights = counts[draws]
    replicates = {}
    for method in (*METHODS, "random_ranking"):
        per_match = []
        for group in groups:
            if method == "random_ranking":
                per_match.append(random_summary(group))
                continue
            values = fantasy_metrics(group, group["actual"].to_numpy(), group[method].to_numpy())
            if method == "direct_v2":
                values["interval_coverage"] = group["actual"].between(group["p10"], group["p90"]).mean()
                values["interval_width"] = (group["p90"] - group["p10"]).mean()
            per_match.append(values)
        samples = {}
        for field in per_match[0].keys() - {"ranked_matches"}:
            values = np.array([row[field] for row in per_match], dtype=float)[draws]
            if field in {"mae", "rmse", "bias", "interval_coverage", "interval_width"}:
                values = np.average(values**2 if field == "rmse" else values, axis=1, weights=weights)
                samples[field] = np.sqrt(values) if field == "rmse" else values
            else:
                valid = np.isfinite(values)
                samples[field] = np.divide(np.nansum(values, axis=1), valid.sum(axis=1),
                                           out=np.full(BOOTSTRAPS, np.nan), where=valid.any(axis=1))
        replicates[method] = samples

    def limits(values):
        sample = values[np.isfinite(values)]
        return np.quantile(sample, [0.025, 0.975]).tolist() if len(sample) else None

    return {
        "metric_ci95": {method: {field: limits(values) for field, values in metrics.items()}
                        for method, metrics in replicates.items()},
        "direct_minus_baseline_ci95": {
            method: {field: limits(replicates["direct_v2"][field] - values)
                     for field, values in metrics.items() if field in replicates["direct_v2"]}
            for method, metrics in replicates.items() if method != "direct_v2"
        },
    }


def evaluate():
    started = perf_counter()
    path = OUT / "evaluation.json"
    if path.exists():
        raise FileExistsError(path)
    manifest = read_json(OUT / "manifest.json")
    assert_frozen(manifest)
    split = pd.read_parquet(DATA / "match_temporal_split.parquet", columns=["match_id", "match_date", "split"])
    split["match_id"] = split["match_id"].astype("string")
    split["match_date"] = calendar_dates(split["match_date"])
    development = split.loc[split["split"].isin(["train", "validation"])]
    holdout = split.loc[split["split"].eq("test")]
    if (not split["match_id"].is_unique or len(development) != 1095 or len(holdout) != 148
            or development["match_date"].max() >= holdout["match_date"].min()
            or set(holdout["match_date"].dt.year) != {2025, 2026}):
        raise ValueError("Unexpected original holdout scope")
    candidate_scope = read_scope("player_match_temporal_split", ["player_id", "split", "fantasy_eligible_candidate"],
                                 holdout["match_id"], numeric_key=True)
    if not candidate_scope["split"].eq("test").all() or candidate_scope.duplicated(KEYS).any():
        raise ValueError("Unexpected holdout player-match manifest")
    metadata = read_scope("player_match_feature_matrix", METADATA, holdout["match_id"])
    if metadata.duplicated(KEYS).any():
        raise ValueError("Duplicate holdout candidate metadata")
    candidates = candidate_scope.loc[candidate_scope["fantasy_eligible_candidate"], KEYS].merge(
        metadata, on=KEYS, validate="one_to_one", how="left",
    )
    if candidates[METADATA].isna().any().any() or set(candidates["match_id"]) != set(holdout["match_id"]):
        raise ValueError("Incomplete eligible holdout candidate metadata")
    candidates["match_date"] = calendar_dates(candidates["match_date"])
    if not candidates["match_date"].eq(candidates["match_id"].map(holdout.set_index("match_id")["match_date"])).all():
        raise ValueError("Candidate and match manifest dates differ")

    config = read_json(FANTASY / "manifest.json")
    original_schema = read_json(DATA / "final_feature_schema.json")
    numerics = config["numeric_features"]
    preprocess = joblib.load(ROOT / manifest["preprocessor"])
    models = {scenario: joblib.load(FANTASY / config["models"][scenario]["artifact"]) for scenario in SCENARIOS}
    v1 = PerformancePredictor(ARTIFACTS, original_schema, targets=list(COMPONENTS), families="hgb")
    weights = manifest["scoring_contract"]["component_weights"]
    offsets = {scenario: manifest["calibration"]["scenarios"][scenario]["offsets"] for scenario in SCENARIOS}
    stats, roles = raw_observations(development["match_id"])
    form = FormHistory(read_scores(development["match_id"]),
                       development.loc[development["split"].eq("train"), "match_id"])

    def predict(day, pool):
        if calendar_dates(stats["match_date"]).max() >= day:
            raise ValueError("Same-day or future performance history")
        original = InferenceFeatureEngine(stats, original_schema).generate(pool)
        advanced = AdvancedFeatureEngine(roles).generate(pool)
        pd.testing.assert_frame_equal(original[KEYS].astype("string"), advanced[KEYS].astype("string"))
        features = pd.concat([original, advanced[list(AdvancedFeatureEngine.numeric_features)]], axis=1)
        return predict_day(features, models, preprocess, v1, weights, offsets, form, day, numerics)

    def advance(day, ids, current):
        nonlocal stats, roles
        new_stats, new_roles = raw_observations(ids)
        if not calendar_dates(new_stats["match_date"]).eq(day).all():
            raise ValueError("Raw observations differ from the completed date")
        stats = pd.concat([stats, new_stats], ignore_index=True)
        roles = pd.concat([roles, new_roles], ignore_index=True)
        form.update(day, current)

    batches, audit = [], []
    partial_actuals = []
    with threadpool_limits(limits=2, user_api="openmp"):
        for day, batch, outcomes in predictions_before_outcomes(
            candidates.groupby("match_date", sort=True), predict, read_scores, advance,
        ):
            batches.append(batch)
            partial_actuals.append(outcomes.assign(actual=outcomes[list(COMPONENTS.values())].sum(axis=1))[KEYS + ["actual"]])
            audit.append({"date": str(day.date()), "matches": int(batch["match_id"].nunique()),
                          "eligible_rows": len(outcomes)})
            if len(audit) % 25 == 0:
                print(f"Evaluated {len(audit)} chronological dates", flush=True)
    completed = pd.concat(batches, ignore_index=True)
    completed["experience"] = pd.cut(completed["history_matches_before"], [-1, 0, 10, 40, np.inf],
                                     labels=manifest["experience_bins"])
    results = {}
    for name in SCENARIOS:
        frame = completed.loc[completed["scenario"].eq(name)]
        results[name] = {
            "overall": point_summary(frame),
            "confidence_intervals": match_bootstrap(frame),
            "by_season": {str(year): {"rows": len(part), "matches": part["match_id"].nunique(),
                                      "metrics": point_summary(part)}
                          for year, part in frame.groupby(frame["match_date"].dt.year)},
            "by_experience": {str(group): {"rows": len(part), "matches": part["match_id"].nunique(),
                                          "metrics": point_summary(part)}
                              for group, part in frame.groupby("experience", observed=True)},
        }
    v1_partial = completed.loc[completed["scenario"].eq(PRIMARY)].drop(columns="actual").merge(
        pd.concat(partial_actuals), on=KEYS, validate="one_to_one",
    )
    report = {
        "version": manifest["version"], "frozen_manifest_sha256": digest(OUT / "manifest.json"),
        "matches": len(holdout), "eligible_rows": len(candidates),
        "ineligible_rows": len(candidate_scope) - len(candidates),
        "first_date": audit[0]["date"], "last_date": audit[-1]["date"], "date_batches": audit,
        "scenarios": results,
        "v1_component_matching_partial_target": fantasy_metrics(
            v1_partial, v1_partial["actual"].to_numpy(), v1_partial["v1_hgb_partial"].to_numpy(),
        ),
        "experience_note": "Within-group ranking compares eligible players in that experience group within each match.",
        "limitations": [
            "Retrospective conditional-performance evaluation using reconstructed eligible participants.",
            "Scoring scenarios are hypothetical role rules. No official fantasy candidate pool, role or credit information is assumed.",
            "Models and calibration are frozen. Earlier completed outcomes update only historical features and statistical baselines.",
            "Match-cluster intervals describe observed-match sampling variation, without accounting for all cross-match dependence.",
        ],
        "execution_seconds": round(perf_counter() - started, 3),
    }
    assert_frozen(manifest)
    write_new(path, report)
    print(f"Evaluated {len(holdout)} matches and {len(candidates)} rows in {report['execution_seconds']}s.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "evaluate"))
    action = cli.parse_args().action
    if action == "freeze":
        freeze()
        print(f"Frozen manifest SHA-256: {digest(OUT / 'manifest.json')}")
    else:
        evaluate()
