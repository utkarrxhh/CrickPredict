from collections import Counter
from itertools import combinations, permutations
import json

import numpy as np
import pandas as pd
import pytest

from crickpredict.fantasy.intelligence import FantasyPredictor, NON_BOWLER, PRIMARY
from crickpredict.fantasy.lineup import FantasyLineupPlanner
from crickpredict.fantasy.optimizer import ContestRules, FantasyXIOptimizer, MODES
from crickpredict.features.advanced import AdvancedFeatureEngine, FIELDS, FLAGS as ROLE_FLAGS
from crickpredict.features.inference import (
    FLAGS, HISTORY_COLUMNS, KEYS, RAW_COLUMNS, InferenceFeatureEngine,
)
from scripts.demonstrate_optimizer_v1 import CONFIG, DESTINATION, synthetic_pool
from scripts.persist_advanced_features_v2 import DATA, digest
from scripts.train_fantasy_intelligence import ARTIFACTS


@pytest.fixture
def fixture_optimizer():
    return FantasyXIOptimizer(ContestRules(**json.loads(CONFIG.read_text())))


@pytest.fixture
def fixture_pool():
    return synthetic_pool()[0]


def ids(lineup):
    return {player["player_id"] for player in lineup["players"]}


def test_rules_and_joint_expected_points(fixture_optimizer, fixture_pool):
    result = fixture_optimizer.optimize(fixture_pool)
    assert result["status"] == "optimal"
    lineup = result["lineups"][0]
    assert len(ids(lineup)) == 11
    assert lineup["credits_used"] <= fixture_optimizer.rules.credit_budget
    assert all(lineup["constraint_verification"].values())
    assert "P04" in ids(lineup)
    assert not {"P19", "P20", "P21"} & ids(lineup)
    values = {player["player_id"]: player for player in lineup["players"]}
    assert lineup["captain"] != lineup["vice_captain"]
    assert values[lineup["captain"]]["multiplier"] == 2
    assert values[lineup["vice_captain"]]["multiplier"] == 1.5
    assert sum(p[MODES["adjusted"]] * p["multiplier"] for p in values.values()) == pytest.approx(
        lineup["projected_points"]
    )
    for role, (low, high) in fixture_optimizer.rules.role_limits.items():
        assert low <= lineup["role_distribution"][role] <= high
    assert all(value <= fixture_optimizer.rules.max_per_franchise
               for value in lineup["franchise_distribution"].values())


def test_candidate_status_unknown_and_conflicting_lock(fixture_optimizer, fixture_pool):
    conditional = fixture_optimizer.optimize(fixture_pool, mode="conditional")
    expected = conditional["lineups"][0]
    assert "P19" in ids(expected)
    assert expected["adjusted_projected_points"] is None
    assert expected["conditional_projected_points"] == expected["objective_value"]
    assert "P20" not in ids(expected)
    unknown_lock = fixture_pool.copy()
    unknown_lock.loc[unknown_lock.player_id.eq("P19"), "locked"] = True
    blocked = fixture_optimizer.optimize(unknown_lock)
    assert blocked["status"] == "infeasible"
    assert "lack known activation" in blocked["diagnostics"][0]
    for player in ("P20", "P21"):
        conflicting = fixture_pool.copy()
        conflicting.loc[conflicting.player_id.eq(player), "locked"] = True
        with pytest.raises(ValueError, match="locked"):
            fixture_optimizer.optimize(conflicting)


@pytest.mark.parametrize("field,value,reason", [
    ("fantasy_role", "OTHER", "Official fantasy role"),
    ("credits", -1, "positive"),
    ("credits", np.inf, "Invalid numerical"),
    ("activation_probability", 0.8, "contradicts"),
    ("participation_adjusted_expected_points", 2, "Adjusted expected points"),
])
def test_invalid_candidate_inputs(fixture_optimizer, fixture_pool, field, value, reason):
    fixture_pool.loc[0, field] = value
    with pytest.raises(ValueError, match=reason):
        fixture_optimizer.optimize(fixture_pool)


def test_duplicate_candidate_and_budget_infeasibility(fixture_optimizer, fixture_pool):
    duplicated = pd.concat([fixture_pool, fixture_pool.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        fixture_optimizer.optimize(duplicated)
    low_budget = FantasyXIOptimizer(ContestRules(credit_budget=30))
    result = low_budget.optimize(fixture_pool)
    assert result["status"] == "infeasible"
    assert any("Budget" in message for message in result["diagnostics"])
    insufficient = fixture_optimizer.optimize(fixture_pool.loc[fixture_pool["fantasy_role"].ne("WK")])
    assert any("WK" in message for message in insufficient["diagnostics"])


def test_alternatives_strategy_and_exposure(fixture_optimizer, fixture_pool):
    result = fixture_optimizer.optimize(fixture_pool, count=3, minimum_difference=2, max_exposure={"P01": 2/3})
    assert result["status"] == "optimal"
    distinct = [ids(lineup) for lineup in result["lineups"]]
    assert len(distinct) == 3
    assert all(len(a - b) >= 2 for a, b in combinations(distinct, 2))
    assert result["max_appearances"]["P01"] == 2
    assert result["player_exposures"].get("P01", 0) <= 2
    assert all(all(lineup["constraint_verification"].values()) for lineup in result["lineups"])
    for strategy in ("conservative", "upside"):
        optimized = fixture_optimizer.optimize(fixture_pool, strategy=strategy)
        selection = optimized["lineups"][0]
        assert optimized["score_column"] == f"{strategy}_score"
        assert selection["objective_value"] == pytest.approx(sum(
            player[f"{strategy}_score"] * player["multiplier"] for player in selection["players"]
        ))
    impossible = fixture_optimizer.optimize(fixture_pool, count=3, max_exposure={"P04": 0.5})
    assert impossible["status"] == "infeasible"
    assert "mandatory player P04" in impossible["diagnostics"][0]


def small_pool(points):
    return pd.DataFrame({
        "player_id": list("abcdefg"), "player_name": list("ABCDEFG"),
        "team": ["T1", "T1", "T1", "T2", "T2", "T2", "T2"],
        "fantasy_role": ["WK", "BAT", "BOWL", "BAT", "AR", "BOWL", "WK"],
        "credits": [5., 6., 5., 4., 4., 6., 3.],
        "conditional_expected_points": points,
        "activation_probability": [1.] * 7,
        "participation_adjusted_expected_points": points,
        "availability_status": ["confirmed_starting_xi"] * 7,
        "model_id": ["synthetic"] * 7,
        "scoring_scenario": [PRIMARY] * 7,
        "locked": [False, False, False, False, True, False, False],
        "excluded": [False, False, False, False, False, True, False],
    })


@pytest.mark.parametrize("points", [[14., 11., 12., 7., 8., 32., 0.],
                                   [-14., -11., -12., -7., -8., -32., -1.]])
@pytest.mark.parametrize("multipliers", [(2, 1.5), (0.5, 1.7)])
def test_independent_exhaustive_optimality(points, multipliers):
    pool = small_pool(points)
    rules = ContestRules(lineup_size=4, credit_budget=18, max_per_franchise=2,
                         role_limits={"WK": [1, 1], "BAT": [1, 2], "AR": [1, 1], "BOWL": [0, 1]},
                         captain_multiplier=multipliers[0], vice_captain_multiplier=multipliers[1])
    possible = []
    for lineup in combinations(list(pool.itertuples(index=False)), 4):
        player_ids = {p.player_id for p in lineup}
        if "e" not in player_ids or "f" in player_ids:
            continue
        if sum(p.credits for p in lineup) > 18 or max(Counter(p.team for p in lineup).values()) > 2:
            continue
        roles = Counter(p.fantasy_role for p in lineup)
        if roles["WK"] != 1 or roles["AR"] != 1 or not 1 <= roles["BAT"] <= 2 or roles["BOWL"] > 1:
            continue
        for captain, vice in permutations(lineup, 2):
            total = sum(p.conditional_expected_points for p in lineup
                        if p.player_id not in {captain.player_id, vice.player_id})
            possible.append(total + multipliers[0] * captain.conditional_expected_points
                            + multipliers[1] * vice.conditional_expected_points)
    result = FantasyXIOptimizer(rules).optimize(pool)["lineups"][0]
    assert result["objective_value"] == pytest.approx(max(possible))
    if max(points) < 0:
        assert result["objective_value"] < 0


def test_ties_and_input_immutability(fixture_optimizer, fixture_pool):
    fixture_pool.loc[fixture_pool["activation_probability"].eq(1), [
        MODES["adjusted"], MODES["conditional"],
    ]] = 10.
    original = fixture_pool.copy(deep=True)
    first = fixture_optimizer.optimize(fixture_pool)["lineups"][0]
    second = fixture_optimizer.optimize(fixture_pool.iloc[::-1])["lineups"][0]
    for field in ("players", "captain", "vice_captain", "objective_value"):
        assert first[field] == second[field]
    pd.testing.assert_frame_equal(fixture_pool, original)


def test_partial_portfolio_reports_diversity_shortfall(fixture_optimizer, fixture_pool):
    result = fixture_optimizer.optimize(fixture_pool, count=2, minimum_difference=11)
    assert result["status"] == "partial"
    assert len(result["lineups"]) == 1
    assert "differences" in result["diagnostics"][0]


def test_real_fantasy_predictor_orchestration_and_artifact_preservation(fixture_optimizer, fixture_pool):
    fantasy_artifacts = ARTIFACTS / "fantasy_v1"
    protected = [
        DATA / "player_match_fantasy_points.parquet",
        ARTIFACTS / "v2_experiments" / "manifest.json",
        fantasy_artifacts / "primary.joblib", fantasy_artifacts / "non_bowler.joblib",
    ]

    def signatures():
        return [(file.stat().st_size, file.stat().st_mtime_ns,
                 digest(file) if file.suffix != ".parquet" else None) for file in protected]

    original = signatures()
    schema = json.loads((DATA / "final_feature_schema.json").read_text())
    history = pd.DataFrame({name: pd.Series(dtype=(
        bool if name in FLAGS else int if name in RAW_COLUMNS else object
    )) for name in HISTORY_COLUMNS})
    roles = pd.DataFrame({name: pd.Series(dtype=(
        bool if name in ROLE_FLAGS else float if name in FIELDS else object
    )) for name in [*KEYS, "match_date", *ROLE_FLAGS, *FIELDS]})
    predictor = FantasyPredictor(fantasy_artifacts, InferenceFeatureEngine(history, schema),
                                 AdvancedFeatureEngine(roles))
    upcoming = fixture_pool.drop(columns=[MODES["adjusted"], MODES["conditional"], "model_id", "scoring_scenario"])
    upcoming = upcoming.assign(
        match_date="2027-03-31", season="2027", venue="Synthetic Venue",
        opponent=upcoming["team"].map({"Cobalt": "Amber", "Amber": "Cobalt"}),
        player_explanation="User-supplied synthetic note",
    )
    original_pool = upcoming.copy(deep=True)
    planner = FantasyLineupPlanner(predictor, fixture_optimizer)
    scored = planner.predict_candidates(upcoming)
    assert scored["player_id"].tolist() == upcoming["player_id"].tolist()
    assert scored.loc[scored["fantasy_role"].eq("BOWL"), "scoring_scenario"].eq(PRIMARY).all()
    assert scored.loc[scored["fantasy_role"].ne("BOWL"), "scoring_scenario"].eq(NON_BOWLER).all()
    assert np.isnan(scored.loc[scored["player_id"].eq("P19"), MODES["adjusted"]]).all()
    assert scored["conditional_p90"].ge(scored["conditional_p10"]).all()
    result = planner.optimize(upcoming)
    assert result["status"] == "optimal"
    assert set(result["model_explanations"]) == {PRIMARY, NON_BOWLER}
    assert all(player["player_explanation"] for player in result["lineups"][0]["players"])
    pd.testing.assert_frame_equal(upcoming, original_pool)
    assert signatures() == original


def test_saved_demonstration():
    report = json.loads((DESTINATION / "synthetic_validation.json").read_text())
    assert report["source"].startswith("Synthetic")
    assert not all(report["naive"]["constraint_verification"].values())
    assert all(report["greedy"]["constraint_verification"].values())
    assert report["optimal_gain_over_greedy"] > 0
