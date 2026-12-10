"""Create an overwrite-protected synthetic comparison for the XI optimizer."""

import json
import os
from itertools import permutations
from pathlib import Path
from time import perf_counter

import pandas as pd
import scipy

from crickpredict.fantasy.lineup import SCENARIO_BY_ROLE
from crickpredict.fantasy.optimizer import (
    MODES, ContestRules, FantasyXIOptimizer, validate_candidates, verify_lineup, weighted_total,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "optimizer_synthetic_pool_v1.json"
CONFIG = ROOT / "configs" / "optimizer_example_v1.json"
DESTINATION = ROOT / "artifacts" / "optimizer_v1"
POINTS = MODES["adjusted"]


def synthetic_pool():
    fixture = json.loads(FIXTURE.read_text())
    frame = pd.DataFrame(fixture["rows"], columns=fixture["columns"])
    frame["player_name"] = "Synthetic " + frame["player_id"]
    frame["match_id"] = "synthetic-optimizer-v1"
    frame["model_id"] = "synthetic-manual-estimate"
    frame["scoring_scenario"] = frame["fantasy_role"].map(SCENARIO_BY_ROLE)
    frame[POINTS] = frame[MODES["conditional"]] * frame["activation_probability"]
    return frame, fixture["source"]


def greedy(ordered, rules):
    """Fill by adjusted score, reserving spots and minimum attainable credits."""
    selected = ordered.loc[ordered["locked"]]
    for index in ordered.index[~ordered["locked"]]:
        if len(selected) == rules.lineup_size:
            break
        proposed = ordered.loc[[*selected.index, index]]
        remaining = ordered.drop(proposed.index)
        role_counts = proposed["fantasy_role"].value_counts().to_dict()
        team_counts = proposed["team"].value_counts().to_dict()
        if (any(value > rules.max_per_franchise for value in team_counts.values())
                or any(role_counts.get(role, 0) > high for role, (_, high) in rules.role_limits.items())):
            continue
        slots = rules.lineup_size - len(proposed)
        required = []
        fills_role_minima = True
        for role, (low, _) in rules.role_limits.items():
            gap = max(0, low - role_counts.get(role, 0))
            cheapest = remaining.loc[remaining["fantasy_role"].eq(role)].nsmallest(gap, "credits")
            required.extend(cheapest.index)
            fills_role_minima &= len(cheapest) == gap
        if not fills_role_minima or len(required) > slots:
            continue
        extra = remaining.drop(required).nsmallest(slots - len(required), "credits")
        lower_bound = proposed["credits"].sum() + remaining.loc[required, "credits"].sum() + extra["credits"].sum()
        if lower_bound <= rules.credit_budget:
            selected = proposed
    return selected


def compare_baseline(selected, rules, locked, excluded):
    # Enumerate captain assignments for each fixed baseline roster. This
    # gives both baselines their best captaincy objective for that roster.
    values = selected.set_index("player_id")[POINTS].to_dict()
    captain, vice = min(
        permutations(values, 2),
        key=lambda pair: (-(rules.captain_multiplier - 1) * values[pair[0]]
                          - (rules.vice_captain_multiplier - 1) * values[pair[1]], *pair),
    )
    return {
        "players": selected["player_id"].tolist(), "captain": captain, "vice_captain": vice,
        "credits_used": float(selected["credits"].sum()),
        "objective_value": weighted_total(selected, POINTS, captain, vice, rules),
        "constraint_verification": verify_lineup(selected, captain, vice, rules, locked, excluded),
    }


def run(destination=DESTINATION):
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    started = perf_counter()
    rules = ContestRules(**json.loads(CONFIG.read_text()))
    optimizer = FantasyXIOptimizer(rules)
    frame, source = synthetic_pool()
    validated = validate_candidates(frame)
    eligible = (~validated["excluded"] & validated["availability_status"].ne("unavailable")
                & validated[POINTS].notna())
    ordered = validated.loc[eligible].sort_values([POINTS, "player_id"], ascending=[False, True])
    locked = validated.loc[validated["locked"], "player_id"]
    excluded = validated.loc[~eligible, "player_id"]
    naive = compare_baseline(ordered.head(rules.lineup_size), rules, locked, excluded)
    start_greedy = perf_counter()
    greedy_result = compare_baseline(greedy(ordered, rules), rules, locked, excluded)
    greedy_result["seconds"] = perf_counter() - start_greedy
    if not all(greedy_result["constraint_verification"].values()):
        raise RuntimeError("The synthetic greedy comparison did not produce a feasible roster")
    optimized = optimizer.optimize(frame)
    alternatives = optimizer.optimize(frame, count=3, minimum_difference=2, max_exposure={"P01": 2/3})
    strategies = {name: optimizer.optimize(frame, strategy=name) for name in ("conservative", "upside")}
    conditional = optimizer.optimize(frame, mode="conditional")
    if any(result["status"] != "optimal"
           for result in (optimized, alternatives, conditional, *strategies.values())):
        raise RuntimeError("The synthetic fixture did not satisfy all demonstration runs")
    best = optimized["lineups"][0]["objective_value"]
    greedy_score = greedy_result["objective_value"]
    report = {
        "source": source, "pool_size": len(frame), "adjusted_selectable_players": int(eligible.sum()),
        "solver": {"name": "scipy.optimize.milp / HiGHS", "scipy_version": scipy.__version__,
                   "binary_blocks": ["selected", "captain", "vice_captain"], "mip_rel_gap": 0.0},
        "naive": naive, "greedy": greedy_result, "optimal": optimized,
        "alternatives": alternatives, "strategies": strategies, "conditional_demo": conditional,
        "optimal_gain_over_greedy": best - greedy_score,
        "optimal_gain_over_greedy_percent": 100 * (best - greedy_score) / abs(greedy_score),
        "execution_seconds": perf_counter() - started,
    }
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    destination.mkdir()
    with (destination / "synthetic_validation.json").open("x") as stream:
        stream.write(content)
    return report


if __name__ == "__main__":
    report = run()
    print(f"Synthetic objective improvement over feasible greedy: {report['optimal_gain_over_greedy']:.3f}")
