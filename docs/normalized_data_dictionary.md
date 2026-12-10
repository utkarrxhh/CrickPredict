# CrickPredict Normalized Data Dictionary

Source: Cricsheet IPL JSON

The original raw files remain unchanged.

## matches

Rows: 1243

Columns:

- `match_id`
- `source_file`
- `data_version`
- `revision`
- `season`
- `match_date`
- `dates_json`
- `match_type`
- `gender`
- `team_1`
- `team_2`
- `venue`
- `venue_id`
- `city`
- `overs_limit`
- `balls_per_over`
- `toss_winner`
- `toss_decision`
- `toss_uncontested`
- `winner`
- `result`
- `outcome_method`
- `win_by_runs`
- `win_by_wickets`
- `eliminator`
- `bowl_out_winner`
- `event_name`
- `event_match_number`
- `player_of_match_json`
- `missing_info_json`
- `outcome_json`

## innings

Rows: 2514

Columns:

- `match_id`
- `innings_number`
- `batting_team`
- `bowling_team`
- `super_over`
- `declared`
- `forfeited`
- `target_runs`
- `target_overs`
- `penalty_runs_pre`
- `penalty_runs_post`
- `absent_hurt_json`
- `powerplays_json`
- `miscounted_overs_json`
- `overs_recorded`
- `deliveries_recorded`
- `legal_deliveries`
- `runs_from_deliveries`
- `wickets_recorded`

## deliveries

Rows: 295732

Columns:

- `match_id`
- `innings_number`
- `batting_team`
- `bowling_team`
- `delivery_sequence`
- `over_number`
- `delivery_in_over_index`
- `actual_delivery`
- `batter`
- `batter_id`
- `bowler`
- `bowler_id`
- `non_striker`
- `non_striker_id`
- `batter_runs`
- `extra_runs`
- `total_runs`
- `wides`
- `noballs`
- `byes`
- `legbyes`
- `penalty_extras`
- `legal_delivery`
- `non_boundary`
- `is_four_boundary`
- `is_six_boundary`
- `wicket_count`
- `extras_json`
- `replacements_json`
- `review_json`

## wickets

Rows: 14705

Columns:

- `match_id`
- `innings_number`
- `delivery_sequence`
- `wicket_index`
- `wicket_kind`
- `player_out`
- `player_out_id`
- `fielder_names_json`
- `fielder_ids_json`

## match_roster

Rows: 27909

Columns:

- `match_id`
- `team`
- `player_id`
- `player_name`

## players

Rows: 809

Columns:

- `player_id`
- `canonical_name`
- `aliases_json`
- `roster_appearances`
