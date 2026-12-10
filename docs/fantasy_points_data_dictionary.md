# Historical Fantasy Points Data Dictionary

## Purpose

This dataset applies the configured current Dream11 T20 scoring rules
to historical IPL player-match performances.

It contains scoring scenarios rather than one falsely precise score
where historical roles, run-out attribution or lineup confirmation
are unavailable.

## Eligibility

- `fantasy_eligible_candidate`: player was roster-listed or a qualifying
  full-match Impact Player / concussion substitute.
- Non-roster participants are retained for provenance but have null
  fantasy-point target columns.
- Starting-XI candidates are reconstructed from Cricsheet replacement
  records and are not represented as independently confirmed official
  Dream11 lineups.

## Batting

- `points_batting_core`: runs, four/six bonuses and highest batting milestone.
- `points_duck_penalty_if_non_bowler`: scenario-only duck penalty.
- `points_strike_rate_if_non_bowler`: scenario-only strike-rate adjustment.

Duck and strike-rate points are not assigned to historical player roles
because the source player dimension does not contain reliable role labels.

## Bowling

- `points_bowling_core_without_haul`: credited wickets, LBW/bowled bonus,
  dot balls, maiden overs and economy-rate adjustment.
- `points_wicket_haul_highest_tier`: highest achieved haul tier.
- `points_wicket_haul_cumulative_alternative`: cumulative sensitivity scenario.

Both haul interpretations are retained because the current official points
table lists the thresholds but does not explicitly document whether
the bonuses stack.

## Fielding and run-outs

- `points_fielding_known`: catches, three-catch bonus and stumpings.
- `points_runout_min`: player-level conservative run-out points.
- `points_runout_max_individual`: maximum individual points possible
  under the recorded fielder involvement, not an additive event total.

Direct-hit status is not available in the source data.
Three-fielder run-outs retain individual attribution uncertainty.

## Scenario targets

The `fantasy_points_*` columns distinguish:
- non-bowler and bowler role scenarios;
- highest-tier and cumulative wicket-haul interpretations;
- conservative run-out point lower bounds;
- individual run-out upper bounds.

The upper bounds for individual players in a three-fielder event must not
be added together.

## Participation bonuses

- `lineup_bonus_candidate_points`: reconstructed starting-XI estimate.
- `substitute_bonus_candidate_points`: qualifying replacement estimate.

These are excluded from historical fantasy-point targets, as required
by the project scoring configuration.

Captain and vice-captain multipliers are not applied.

## Super Overs

Super Over performance is excluded from the scoring targets.

## Outputs

- `data/processed/player_match_fantasy_points.parquet`
- `data/processed/runout_attribution_audit.parquet`
- SQLite: `player_match_fantasy_points`
- SQLite: `runout_attribution_audit`
