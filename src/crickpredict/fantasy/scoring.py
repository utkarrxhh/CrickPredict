from collections import Counter, defaultdict
import json


def batting_milestone_points(runs):
    """Award only the highest T20 batting milestone."""
    runs = int(runs)

    if runs >= 100:
        return 16
    if runs >= 75:
        return 12
    if runs >= 50:
        return 8
    if runs >= 25:
        return 4
    return 0


def strike_rate_adjustment(runs, balls, minimum_balls=10):
    """Dream11 T20 strike-rate adjustment; applies only to non-bowlers."""
    runs = float(runs)
    balls = int(balls)

    if balls < minimum_balls or balls <= 0:
        return 0

    strike_rate = round((runs / balls) * 100, 2)

    if strike_rate > 170:
        return 6
    if 150.01 <= strike_rate <= 170:
        return 4
    if 130 <= strike_rate <= 150:
        return 2
    if 60 <= strike_rate <= 70:
        return -2
    if 50 <= strike_rate < 60:
        return -4
    if strike_rate < 50:
        return -6

    return 0


def economy_rate_adjustment(
    runs_conceded,
    legal_balls,
    minimum_legal_balls=12
):
    """Dream11 T20 economy-rate adjustment."""
    runs_conceded = float(runs_conceded)
    legal_balls = int(legal_balls)

    if legal_balls < minimum_legal_balls:
        return 0

    if legal_balls <= 0:
        return 0

    economy = round(
        runs_conceded / (legal_balls / 6),
        2
    )

    if economy < 5:
        return 6
    if economy < 6:
        return 4
    if economy <= 7:
        return 2
    if 10 <= economy <= 11:
        return -2
    if 11.01 <= economy <= 12:
        return -4
    if economy > 12:
        return -6

    return 0


def wicket_haul_highest_tier(wickets):
    """
    Primary interpretation:
    award the bonus for the highest achieved wicket-haul tier.
    """
    wickets = int(wickets)

    if wickets >= 5:
        return 12
    if wickets == 4:
        return 8
    if wickets == 3:
        return 4

    return 0


def wicket_haul_cumulative(wickets):
    """
    Alternative interpretation for sensitivity analysis.
    Adds every achieved threshold.
    """
    wickets = int(wickets)

    return (
        (4 if wickets >= 3 else 0)
        + (8 if wickets >= 4 else 0)
        + (12 if wickets >= 5 else 0)
    )


def runout_player_point_bounds(runouts, valid_player_match_keys):
    """
    Build conservative player-level run-out point bounds.

    One recorded fielder:
        Minimum +6; maximum +12 because direct-hit status is unknown.

    Two recorded fielders:
        +6 each, assuming both are the two credited fielders.

    Three recorded fielders:
        Only two can receive +6. Their identities cannot be determined
        from an unordered three-player list, so each has a 0-to-6 range.

    Zero recorded fielders:
        No player attribution is possible.

    The upper bounds for three-fielder events are individual possibilities
    and must not be added together as though all three can score.
    """
    bounds = defaultdict(lambda: {
        "points_runout_min": 0,
        "points_runout_max_individual": 0,
        "runout_named_events": 0,
        "runout_single_fielder_uncertain_events": 0,
        "runout_two_fielder_exact_events": 0,
        "runout_three_fielder_candidate_events": 0,
    })

    audit_rows = []
    distribution = Counter()
    named_involvements = 0
    events_without_fielders = 0

    for row in runouts.itertuples(index=False):
        match_id = int(row.match_id)

        raw_ids = row.fielder_ids_json

        if raw_ids is None:
            fielder_ids = []
        else:
            try:
                if raw_ids != raw_ids:
                    fielder_ids = []
                else:
                    fielder_ids = json.loads(raw_ids)
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Invalid fielder_ids_json for match {match_id}"
                ) from exc

        fielder_ids = [str(pid) for pid in fielder_ids]

        if len(fielder_ids) != len(set(fielder_ids)):
            raise ValueError(
                f"Duplicate fielder ID in run-out: match {match_id}"
            )

        count = len(fielder_ids)

        if count > 3:
            raise ValueError(
                f"Unexpected fielder count {count} in match {match_id}"
            )

        distribution[count] += 1
        named_involvements += count

        event_id = (
            match_id,
            int(row.innings_number),
            int(row.delivery_sequence),
            int(row.wicket_index),
        )

        if count == 0:
            events_without_fielders += 1
            status = "no_fielder_recorded"
            event_min = 0
            event_max = None

        elif count == 1:
            status = "single_fielder_direct_hit_unknown"
            event_min = 6
            event_max = 12

        elif count == 2:
            status = "two_fielders_non_direct"
            event_min = 12
            event_max = 12

        else:
            status = "three_fielders_last_two_unknown"
            event_min = 12
            event_max = 12

        for player_id in fielder_ids:
            key = (match_id, player_id)

            if key not in valid_player_match_keys:
                raise ValueError(
                    f"Run-out fielder missing from player-match records: {key}"
                )

            item = bounds[key]
            item["runout_named_events"] += 1

            if count == 1:
                item["points_runout_min"] += 6
                item["points_runout_max_individual"] += 12
                item["runout_single_fielder_uncertain_events"] += 1

            elif count == 2:
                item["points_runout_min"] += 6
                item["points_runout_max_individual"] += 6
                item["runout_two_fielder_exact_events"] += 1

            elif count == 3:
                item["points_runout_max_individual"] += 6
                item["runout_three_fielder_candidate_events"] += 1

        audit_rows.append({
            "match_id": match_id,
            "innings_number": int(row.innings_number),
            "delivery_sequence": int(row.delivery_sequence),
            "wicket_index": int(row.wicket_index),
            "fielder_ids_json": json.dumps(fielder_ids),
            "fielder_count": count,
            "attribution_status": status,
            "event_min_points": event_min,
            "event_max_points": event_max,
        })

    summary = {
        "run_out_events": len(runouts),
        "fielder_count_distribution": {
            str(k): int(v)
            for k, v in sorted(distribution.items())
        },
        "named_fielder_involvements": named_involvements,
        "events_without_fielder_records": events_without_fielders,
        "single_fielder_direct_hit_unknown_events": distribution[1],
        "two_fielder_events": distribution[2],
        "three_fielder_identity_ambiguous_events": distribution[3],
    }

    return dict(bounds), audit_rows, summary
