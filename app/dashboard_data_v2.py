"""Corrected illustrative pilot and read-only final report integration."""

from datetime import datetime, timezone

import pandas as pd

from app.dashboard_data_v1 import (
    ROOT, ARTIFACTS, MatchContext, MatchInput, export_csv, read_candidate_csv, read_development, validate_inputs,
    CANDIDATE_FIELDS,
)

FIXTURE = ROOT / "tests" / "fixtures" / "dashboard_pilot_v2.csv"
PILOT_ID = "1426297"


class CorrectedPilotProvider:
    """Combine the historical match identity with openly illustrative contest inputs."""

    def load(self, context, payload, registry):
        if context is not None or payload is not None:
            raise ValueError("The corrected pilot uses its versioned fixture and match context.")
        draft = read_candidate_csv(FIXTURE.read_bytes())
        metadata = read_development("matches", ["match_date", "team_1", "team_2", "venue"],
                                    match_ids=[PILOT_ID]).iloc[0]
        source_players = read_development("player_match_stats", ["player_id", "team"], match_ids=[PILOT_ID])
        if not set(zip(draft["player_id"], draft["team"])) <= set(zip(source_players["player_id"], source_players["team"])):
            raise ValueError("The corrected fixture contains a player outside the historical pilot roster.")
        match = MatchContext(pd.Timestamp(metadata["match_date"]).date(), metadata["team_1"],
                             metadata["team_2"], metadata["venue"])
        assumptions = (
            "Historical match and player identities from 10 May 2024. The 22-player pool, plausible "
            "cricketing role labels, credits, availability, activation probabilities and locks are illustrative. "
            "Official historical Dream11 classifications and contest inputs are unverified. "
            "The app regenerates predictions using development history strictly before the pilot date."
        )
        return MatchInput(match, validate_inputs(match, draft, registry), "Corrected historical pilot V2",
                          "historical_pilot_v2", datetime.now(timezone.utc), assumptions)


def corrected_example(registry):
    pilot = CorrectedPilotProvider().load(None, None, registry)
    return pilot.context, export_csv(pilot.candidates[list(CANDIDATE_FIELDS)])
