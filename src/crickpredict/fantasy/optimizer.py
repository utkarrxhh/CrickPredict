"""Binary fantasy lineup and captaincy optimization."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import floor, nextafter
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, eye, hstack, vstack

from crickpredict.fantasy.intelligence import STATUSES
from crickpredict.features.inference import require_columns
from crickpredict.features.role_history import normalize_identifiers, validate_unique

ROLES = ("WK", "BAT", "AR", "BOWL")
MODES = {
    "adjusted": "participation_adjusted_expected_points",
    "conditional": "conditional_expected_points",
}
STRATEGIES = {"expected": None, "conservative": "conservative_score", "upside": "upside_score"}
REQUIRED = (
    "player_id", "player_name", "team", "fantasy_role", "credits",
    "conditional_expected_points", "participation_adjusted_expected_points", "availability_status",
    "model_id", "scoring_scenario",
)


@dataclass(frozen=True)
class ContestRules:
    """Versioned contest settings. Defaults are illustrative."""

    version: str = "illustrative_v1"
    description: str = "Illustrative settings for testing."
    lineup_size: int = 11
    credit_budget: float = 100.0
    max_per_franchise: int = 7
    role_limits: Mapping | None = None
    captain_multiplier: float = 2.0
    vice_captain_multiplier: float = 1.5

    def __post_init__(self):
        _integer(self.lineup_size, "lineup_size", 2)
        _integer(self.max_per_franchise, "max_per_franchise", 1)
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("Contest version must be nonempty")
        if isinstance(self.credit_budget, (bool, np.bool_)) or not (
            isinstance(self.credit_budget, (int, float)) and np.isfinite(self.credit_budget)
            and self.credit_budget > 0
        ):
            raise ValueError("Credit budget must be positive and finite")
        for multiplier in (self.captain_multiplier, self.vice_captain_multiplier):
            if isinstance(multiplier, (bool, np.bool_)) or not (
                isinstance(multiplier, (int, float)) and np.isfinite(multiplier) and multiplier >= 0
            ):
                raise ValueError("Multipliers must be finite and nonnegative")
        limits = self.role_limits
        if limits is None:
            limits = dict(zip(ROLES, ((1, 4), (1, 6), (1, 4), (1, 6))))
        if not isinstance(limits, Mapping) or set(limits) != set(ROLES):
            raise ValueError("Specify bounds for all four official roles")
        normalized = {}
        for role in ROLES:
            band = limits[role]
            if not isinstance(band, (tuple, list)) or len(band) != 2:
                raise ValueError(f"Expected minimum and maximum for {role}")
            low = _integer(band[0], f"{role} minimum", 0)
            high = _integer(band[1], f"{role} maximum", low)
            normalized[role] = (low, high)
        if not (sum(low for low, _ in normalized.values()) <= self.lineup_size
                <= sum(high for _, high in normalized.values())):
            raise ValueError("Role bounds cannot sum to the lineup size")
        object.__setattr__(self, "role_limits", normalized)


def _integer(value, label, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{label} must be an integer of at least {minimum}")
    return int(value)


def _numerical(frame, name, missing=False):
    if any(isinstance(value, (bool, np.bool_)) for value in frame[name]):
        raise ValueError(f"Expected numerical {name}")
    values = pd.to_numeric(frame[name], errors="raise").to_numpy(dtype=float, na_value=np.nan, copy=True)
    if np.isinf(values).any() or (not missing and np.isnan(values).any()):
        raise ValueError(f"Invalid numerical {name}")
    return values


def validate_candidates(candidates):
    """Validate and copy candidates, retaining supplied explanation metadata."""
    require_columns(candidates, REQUIRED, "Optimizer candidates")
    frame = candidates.copy().reset_index(drop=True)
    for name in ("player_id", "player_name", "team", "model_id", "scoring_scenario"):
        if not frame[name].map(lambda value: isinstance(value, str)).all():
            raise ValueError(f"Expected string {name}")
    normalize_identifiers(frame, ["player_id", "player_name", "team", "model_id", "scoring_scenario"],
                          "Optimizer candidates")
    if any(frame[name].str.strip().ne(frame[name]).any()
           for name in ("player_id", "team", "model_id", "scoring_scenario")):
        raise ValueError("Candidate identifiers must have no surrounding whitespace")
    validate_unique(frame, ["player_id"], "Optimizer candidates")
    if "match_id" in frame and len(frame) and (frame["match_id"].isna().any() or frame["match_id"].nunique() != 1):
        raise ValueError("An optimizer pool must contain exactly one match")
    if not frame["fantasy_role"].isin(ROLES).all():
        raise ValueError("Official fantasy role must be WK, BAT, AR or BOWL")
    if not frame["availability_status"].isin(STATUSES).all():
        raise ValueError("Invalid availability status")
    for flag in ("locked", "excluded"):
        if flag not in frame:
            frame[flag] = False
        if not pd.api.types.is_bool_dtype(frame[flag]) or frame[flag].isna().any():
            raise ValueError(f"{flag} must be boolean")
    unavailable = frame["availability_status"].eq("unavailable")
    if (frame["locked"] & (frame["excluded"] | unavailable)).any():
        raise ValueError("A locked player cannot be excluded or unavailable")
    frame["credits"] = _numerical(frame, "credits")
    if frame["credits"].le(0).any():
        raise ValueError("Credits must be positive")
    frame[MODES["conditional"]] = _numerical(frame, MODES["conditional"])
    if "activation_probability" not in frame:
        frame["activation_probability"] = np.nan
    probability = _numerical(frame, "activation_probability", missing=True)
    if ((probability < 0) | (probability > 1)).any():
        raise ValueError("Activation probabilities must be within [0, 1]")
    for status, required_probability in (("unavailable", 0.0), ("confirmed_starting_xi", 1.0)):
        mask = frame["availability_status"].eq(status).to_numpy()
        supplied = mask & np.isfinite(probability)
        if (probability[supplied] != required_probability).any():
            raise ValueError(f"Activation probability contradicts {status}")
        probability[mask] = required_probability
    adjusted = _numerical(frame, MODES["adjusted"], missing=True)
    expected = frame[MODES["conditional"]].to_numpy() * probability
    if not np.allclose(adjusted, expected, rtol=1e-9, atol=1e-9, equal_nan=True):
        raise ValueError("Adjusted expected points must equal conditional mean times known activation probability")
    frame["activation_probability"] = probability
    frame[MODES["adjusted"]] = adjusted
    for name in STRATEGIES.values():
        if name is not None and name in frame:
            frame[name] = _numerical(frame, name, missing=True)
    return frame.sort_values("player_id").reset_index(drop=True)


def verify_lineup(selected, captain, vice_captain, rules, locked=(), excluded=()):
    """Independently verify a proposed roster and captain assignments."""
    counts = selected["fantasy_role"].value_counts().to_dict()
    teams = selected["team"].value_counts().to_dict()
    ids = set(selected["player_id"])
    return {
        "lineup_size": len(selected) == rules.lineup_size and len(ids) == rules.lineup_size,
        "credit_budget": float(selected["credits"].sum()) <= rules.credit_budget + 1e-8,
        "role_limits": all(low <= counts.get(role, 0) <= high
                           for role, (low, high) in rules.role_limits.items()),
        "franchise_limits": all(value <= rules.max_per_franchise for value in teams.values()),
        "captain_and_vice": captain in ids and vice_captain in ids and captain != vice_captain,
        "mandatory": set(locked) <= ids,
        "exclusions": not bool(set(excluded) & ids or selected["excluded"].any()
                               or selected["availability_status"].eq("unavailable").any()),
    }


def weighted_total(selected, column, captain, vice, rules):
    values = selected.set_index("player_id")[column]
    total = (values.sum(skipna=False) + (rules.captain_multiplier - 1) * values[captain]
             + (rules.vice_captain_multiplier - 1) * values[vice])
    return float(total) if pd.notna(total) else None


def _constraints(pool, rules, previous, difference):
    n = len(pool)
    selected_rows = [np.ones(n), pool["credits"].to_numpy()]
    lower = [rules.lineup_size, -np.inf]
    upper = [rules.lineup_size, rules.credit_budget]
    for role, (low, high) in rules.role_limits.items():
        selected_rows.append(pool["fantasy_role"].eq(role).to_numpy(dtype=float))
        lower.append(low)
        upper.append(high)
    for team in pool["team"].unique():
        selected_rows.append(pool["team"].eq(team).to_numpy(dtype=float))
        lower.append(-np.inf)
        upper.append(rules.max_per_franchise)
    for ids in previous:
        selected_rows.append(pool["player_id"].isin(ids).to_numpy(dtype=float))
        lower.append(-np.inf)
        upper.append(rules.lineup_size - difference)

    rows = len(selected_rows)
    matrix = vstack([
        hstack([coo_matrix(np.vstack(selected_rows)), coo_matrix((rows, 2 * n))]),
        coo_matrix(np.vstack([np.repeat([0, 1, 0], n), np.repeat([0, 0, 1], n)])),
        hstack([-eye(n), eye(n), eye(n)]),
    ], format="csc")
    return LinearConstraint(matrix, [*lower, 1, 1, *np.full(n, -np.inf)],
                            [*upper, 1, 1, *np.zeros(n)])


def _diagnostics(pool, rules):
    messages = []
    if len(pool) < rules.lineup_size:
        messages.append(f"Only {len(pool)} selectable players for {rules.lineup_size} places.")
    locked = pool.loc[pool["locked"]]
    if len(locked) > rules.lineup_size:
        messages.append(f"{len(locked)} mandatory players exceed the lineup size.")
    if sum(min(count, rules.max_per_franchise) for count in Counter(pool["team"]).values()) < rules.lineup_size:
        messages.append("Franchise caps leave too few selectable places.")
    for team, count in Counter(locked["team"]).items():
        if count > rules.max_per_franchise:
            messages.append(f"Mandatory players from {team} exceed the franchise cap.")
    cheapest = locked["credits"].sum()
    fill = rules.lineup_size - len(locked)
    if fill >= 0:
        cheapest += pool.loc[~pool["locked"], "credits"].nsmallest(fill).sum()
    if cheapest > rules.credit_budget + 1e-8:
        messages.append(f"Budget is below the unconstrained minimum of {cheapest:.2f} credits.")
    for role, (low, high) in rules.role_limits.items():
        count = int(pool["fantasy_role"].eq(role).sum())
        if count < low:
            messages.append(f"Only {count} selectable {role} players for a minimum of {low}.")
        if locked["fantasy_role"].eq(role).sum() > high:
            messages.append(f"Mandatory {role} players exceed the role cap of {high}.")
    return messages


def _exposure_caps(players, requested, max_exposure):
    supplied = max_exposure if isinstance(max_exposure, Mapping) else dict.fromkeys(players, max_exposure)
    if set(supplied) - set(players):
        raise ValueError("Exposure limit supplied for unknown player")
    caps = {}
    for player in players:
        fraction = supplied.get(player)
        if fraction is None:
            caps[player] = requested
            continue
        if isinstance(fraction, (bool, np.bool_)) or not isinstance(fraction, (float, int)) or not 0 <= fraction <= 1:
            raise ValueError("Exposure fractions must be within [0, 1]")
        count_limit = nextafter(fraction * requested, float("inf"))
        caps[player] = min(requested, floor(count_limit))
    return caps


def _solve(pool, rules, score, previous, difference):
    n = len(pool)
    values = pool[score].to_numpy()
    objective = np.concatenate([values, values * (rules.captain_multiplier - 1),
                                values * (rules.vice_captain_multiplier - 1)])
    if not np.isfinite(objective).all():
        raise ValueError("Nonfinite optimization objective")
    objective /= max(1.0, float(np.abs(objective).max()))
    bounds = Bounds(np.concatenate([pool["locked"].to_numpy(dtype=float), np.zeros(2 * n)]),
                    np.ones(3 * n))
    constraint = _constraints(pool, rules, previous, difference)
    options = {"mip_rel_gap": 0.0}
    integrality = np.ones(3 * n, dtype=np.uint8)
    start = perf_counter()
    primary = milp(-objective, integrality=integrality, bounds=bounds, constraints=constraint, options=options)
    tie_break = False
    if primary.status == 0:
        incumbent = np.rint(primary.x)
        optimum = float(objective @ incumbent)
        # Keep the primary objective fixed, then prefer lower aggregate
        # player-ID ranks and lower captain and vice-captain ID ranks.
        rank = np.arange(n, dtype=float)
        secondary = np.concatenate([rank * n**2, rank * n, rank])
        keep_score = LinearConstraint(objective[None, :], optimum, np.inf)
        refined = milp(secondary, integrality=integrality, bounds=bounds,
                       constraints=[constraint, keep_score], options=options)
        if refined.status == 0 and float(objective @ np.rint(refined.x)) >= optimum - 1e-10:
            incumbent = np.rint(refined.x)
            tie_break = True
        solution = incumbent.astype(bool)
    else:
        solution = None
    return primary, solution, perf_counter() - start, tie_break


class FantasyXIOptimizer:
    """Solve a one-match lineup or a sequential portfolio of distinct lineups."""

    def __init__(self, rules=None):
        self.rules = ContestRules() if rules is None else rules
        if not isinstance(self.rules, ContestRules):
            raise TypeError("Expected ContestRules")

    def optimize(self, candidates, *, mode="adjusted", strategy="expected", count=1,
                 minimum_difference=1, max_exposure=None):
        count = _integer(count, "count", 1)
        minimum_difference = _integer(minimum_difference, "minimum_difference", 1)
        if minimum_difference > self.rules.lineup_size:
            raise ValueError("Minimum difference cannot exceed lineup size")
        if mode not in MODES or strategy not in STRATEGIES:
            raise ValueError("Unknown optimization mode or strategy")
        frame = validate_candidates(candidates)
        score = STRATEGIES[strategy] or MODES[mode]
        if score not in frame:
            raise ValueError(f"Strategy requires {score}")
        caps = _exposure_caps(frame["player_id"], count, max_exposure)
        permitted = ~frame["excluded"] & frame["availability_status"].ne("unavailable")
        unknown = permitted & frame["activation_probability"].isna()
        eligible = permitted & (~unknown if mode == "adjusted" else True)
        blocked = frame.loc[~eligible, "player_id"].tolist()
        if frame.loc[eligible, score].isna().any():
            raise ValueError(f"Missing {score} for selectable players")

        warnings = [
            "Contest settings and external roles, credits and availability should be verified by the caller.",
            "Projected totals are sums of marginal means; they do not describe joint lineup risk.",
        ]
        if mode == "conditional":
            warnings.append("Conditional-performance mode assumes each selected player's performance given activation.")
        elif unknown.any():
            warnings.append(f"{int(unknown.sum())} candidates with unknown activation were excluded from adjusted mode.")
        if strategy != "expected":
            warnings.append(f"The objective uses caller-supplied {strategy} scores in the declared {mode} mode.")
        if count > 1:
            warnings.append("Alternatives are optimized sequentially; portfolio exposure limits do not imply a globally optimal portfolio.")
        result = {
            "status": "optimal", "mode": mode, "strategy": strategy, "score_column": score,
            "rules": asdict(self.rules), "requested_lineups": count, "minimum_difference": minimum_difference,
            "warnings": warnings, "unknown_activation_player_ids": frame.loc[unknown, "player_id"].tolist(),
            "lineups": [], "diagnostics": [], "solver_seconds": 0.0, "solver_messages": [],
        }
        locked = frame.loc[frame["locked"], "player_id"].tolist()
        impossible_locks = set(locked) & set(blocked)
        if impossible_locks:
            result["diagnostics"].append(f"Mandatory players lack known activation: {', '.join(sorted(impossible_locks))}.")
        for player in locked:
            if caps[player] < count:
                result["diagnostics"].append(f"Exposure cap for mandatory player {player} allows fewer than {count} lineups.")

        previous = []
        appearances = Counter()
        while len(previous) < count and not result["diagnostics"]:
            usable = frame["player_id"].map(lambda player: appearances[player] < caps[player])
            pool = frame.loc[eligible & usable].reset_index(drop=True)
            result["diagnostics"].extend(_diagnostics(pool, self.rules))
            if result["diagnostics"]:
                break
            solved, decisions, duration, tied = _solve(pool, self.rules, score, previous, minimum_difference)
            result["solver_seconds"] += duration
            result["solver_messages"].append(str(solved.message))
            if decisions is None:
                result["status"] = "infeasible" if solved.status == 2 else "solver_error"
                qualifier = " after enforcing lineup differences and exposure limits" if previous else ""
                result["diagnostics"].append(
                    f"No feasible combined role, franchise, credit and mandatory solution{qualifier}."
                    if solved.status == 2 else f"Solver did not establish optimality: {solved.message}"
                )
                break
            selected_mask, captain_mask, vice_mask = np.split(decisions, 3)
            selected = pool.loc[selected_mask].copy()
            if captain_mask.sum() != 1 or vice_mask.sum() != 1:
                raise RuntimeError("Solver returned invalid captain assignments")
            captain = pool.loc[captain_mask, "player_id"].iloc[0]
            vice = pool.loc[vice_mask, "player_id"].iloc[0]
            ids = set(selected["player_id"])
            verification = verify_lineup(selected, captain, vice, self.rules, locked, blocked)
            verification["minimum_difference"] = all(len(ids - prior) >= minimum_difference for prior in previous)
            verification["exposure_caps"] = all(appearances[player] + 1 <= caps[player] for player in ids)
            if not all(verification.values()):
                raise RuntimeError(f"Solver output failed independent verification: {verification}")
            previous.append(ids)
            appearances.update(ids)
            selected["multiplier"] = 1.0
            selected.loc[selected["player_id"].eq(captain), "multiplier"] = self.rules.captain_multiplier
            selected.loc[selected["player_id"].eq(vice), "multiplier"] = self.rules.vice_captain_multiplier
            selected["lineup_objective_contribution"] = selected[score] * selected["multiplier"]
            selected["projected_points_contribution"] = selected[MODES[mode]] * selected["multiplier"]
            credits = float(selected["credits"].sum())
            result["lineups"].append({
                "players": selected.astype(object).where(selected.notna(), None).to_dict("records"),
                "captain": captain, "vice_captain": vice, "credits_used": credits,
                "credits_remaining": round(self.rules.credit_budget - credits, 10),
                "role_distribution": {role: int(selected["fantasy_role"].eq(role).sum()) for role in ROLES},
                "franchise_distribution": selected["team"].value_counts().to_dict(),
                "projected_points": weighted_total(selected, MODES[mode], captain, vice, self.rules),
                "conditional_projected_points": weighted_total(selected, MODES["conditional"], captain, vice, self.rules),
                "adjusted_projected_points": weighted_total(selected, MODES["adjusted"], captain, vice, self.rules),
                "objective_value": weighted_total(selected, score, captain, vice, self.rules),
                "model_ids": sorted(selected["model_id"].unique()),
                "scoring_scenarios": sorted(selected["scoring_scenario"].unique()),
                "status": "optimal", "constraint_verification": verification,
                "tie_break_applied": tied, "solver_seconds": duration,
            })
        if len(previous) != count and result["status"] != "solver_error":
            result["status"] = "partial" if previous else "infeasible"
        result["player_exposures"] = dict(sorted(appearances.items()))
        result["max_appearances"] = caps
        if result["status"] == "partial" and max_exposure is not None:
            result["warnings"].append("Appearance caps are measured against the requested lineup count, including for partial portfolios.")
        return result
