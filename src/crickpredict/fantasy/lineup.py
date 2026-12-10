"""Connect externally supplied contest inputs to fantasy predictions and MILP."""

import pandas as pd

from crickpredict.features.inference import KEYS, METADATA, require_columns
from crickpredict.features.role_history import normalize_identifiers, validate_unique
from crickpredict.fantasy.intelligence import NON_BOWLER, PRIMARY
from crickpredict.fantasy.optimizer import ROLES

SCENARIO_BY_ROLE = {"WK": NON_BOWLER, "BAT": NON_BOWLER, "AR": NON_BOWLER, "BOWL": PRIMARY}
CONTEST_FIELDS = ("fantasy_role", "credits", "locked", "excluded", "conservative_score", "upside_score",
                  "player_explanation")


class FantasyLineupPlanner:
    """Produce scenario-aligned optimizer candidates for one upcoming match."""

    def __init__(self, predictor, optimizer):
        self.predictor = predictor
        self.optimizer = optimizer

    def predict_candidates(self, candidates):
        required = [*METADATA, "availability_status", "fantasy_role", "credits"]
        require_columns(candidates, required, "Contest pool")
        frame = candidates.copy().reset_index(drop=True)
        normalize_identifiers(frame, KEYS, "Contest pool")
        validate_unique(frame, ["player_id"], "Contest pool")
        if frame["match_id"].nunique() > 1:
            raise ValueError("A contest pool must contain exactly one match")
        if not frame["fantasy_role"].isin(ROLES).all():
            raise ValueError("Official fantasy role must be supplied for every candidate")
        assigned = frame["fantasy_role"].map(SCENARIO_BY_ROLE)
        blocks = []
        for scenario in (PRIMARY, NON_BOWLER):
            subset = frame.loc[assigned.eq(scenario)]
            if not subset.empty:
                predicted = self.predictor.predict(subset, scenario=scenario)
                pd.testing.assert_frame_equal(
                    predicted[KEYS].astype("string").reset_index(drop=True),
                    subset[KEYS].astype("string").reset_index(drop=True), check_exact=True,
                )
                if not predicted["scoring_scenario"].eq(scenario).all():
                    raise RuntimeError("Fantasy predictor returned an unexpected scoring scenario")
                blocks.append(predicted)
        if not blocks:
            blocks.append(self.predictor.predict(frame, scenario=PRIMARY))
        predictions = pd.concat(blocks, ignore_index=True)
        fields = [name for name in CONTEST_FIELDS if name in frame
                  and (name != "player_explanation" or name not in predictions)]
        if set(fields) & set(predictions):
            raise RuntimeError("Contest fields overlap fantasy predictions")
        return frame[[*KEYS, *fields]].merge(predictions, on=KEYS, sort=False, validate="one_to_one")

    def optimize(self, candidates, **options):
        predicted = self.predict_candidates(candidates)
        result = self.optimizer.optimize(predicted, **options)
        explain = getattr(self.predictor, "explain", None)
        if callable(explain):
            used_scenarios = sorted({scenario for lineup in result["lineups"]
                                     for scenario in lineup["scoring_scenarios"]})
            result["model_explanations"] = {scenario: explain(scenario) for scenario in used_scenarios}
        return result
