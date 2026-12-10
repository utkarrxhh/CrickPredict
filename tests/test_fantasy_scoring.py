import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crickpredict.fantasy.scoring import (
    batting_milestone_points,
    strike_rate_adjustment,
    economy_rate_adjustment,
    wicket_haul_highest_tier,
    wicket_haul_cumulative,
    runout_player_point_bounds,
)


def test_batting_milestones():
    cases = {
        0: 0,
        24: 0,
        25: 4,
        49: 4,
        50: 8,
        74: 8,
        75: 12,
        99: 12,
        100: 16,
        150: 16,
    }

    for runs, expected in cases.items():
        assert batting_milestone_points(runs) == expected


def test_strike_rate_minimum_balls():
    assert strike_rate_adjustment(20, 9) == 0
    assert strike_rate_adjustment(20, 10) == 6


def test_strike_rate_bands():
    cases = [
        (18, 10, 6),    # 180
        (16, 10, 4),    # 160
        (14, 10, 2),    # 140
        (10, 10, 0),    # 100
        (7, 10, -2),    # 70
        (5.5, 10, -4),  # 55
        (4, 10, -6),    # 40
    ]

    for runs, balls, expected in cases:
        assert strike_rate_adjustment(runs, balls) == expected


def test_economy_minimum_balls():
    assert economy_rate_adjustment(8, 6) == 0
    assert economy_rate_adjustment(8, 12) == 6


def test_economy_bands():
    cases = [
        (8, 12, 6),       # 4.00
        (11, 12, 4),      # 5.50
        (13, 12, 2),      # 6.50
        (16, 12, 0),      # 8.00
        (21, 12, -2),     # 10.50
        (23, 12, -4),     # 11.50
        (25, 12, -6),     # 12.50
    ]

    for runs, balls, expected in cases:
        assert economy_rate_adjustment(runs, balls) == expected


def test_wicket_haul_interpretations():
    assert wicket_haul_highest_tier(2) == 0
    assert wicket_haul_highest_tier(3) == 4
    assert wicket_haul_highest_tier(4) == 8
    assert wicket_haul_highest_tier(5) == 12
    assert wicket_haul_highest_tier(6) == 12

    assert wicket_haul_cumulative(3) == 4
    assert wicket_haul_cumulative(4) == 12
    assert wicket_haul_cumulative(5) == 24


def test_runout_bounds():
    runouts = pd.DataFrame([
        {
            "match_id": 1,
            "innings_number": 1,
            "delivery_sequence": 10,
            "wicket_index": 1,
            "fielder_ids_json": '["A"]',
        },
        {
            "match_id": 1,
            "innings_number": 1,
            "delivery_sequence": 20,
            "wicket_index": 1,
            "fielder_ids_json": '["B", "C"]',
        },
        {
            "match_id": 1,
            "innings_number": 1,
            "delivery_sequence": 30,
            "wicket_index": 1,
            "fielder_ids_json": '["A", "B", "C"]',
        },
        {
            "match_id": 1,
            "innings_number": 1,
            "delivery_sequence": 40,
            "wicket_index": 1,
            "fielder_ids_json": "[]",
        },
    ])

    valid_keys = {
        (1, "A"),
        (1, "B"),
        (1, "C"),
    }

    bounds, audit, summary = runout_player_point_bounds(
        runouts,
        valid_keys
    )

    assert bounds[(1, "A")]["points_runout_min"] == 6
    assert bounds[(1, "A")]["points_runout_max_individual"] == 18

    assert bounds[(1, "B")]["points_runout_min"] == 6
    assert bounds[(1, "B")]["points_runout_max_individual"] == 12

    assert bounds[(1, "C")]["points_runout_min"] == 6
    assert bounds[(1, "C")]["points_runout_max_individual"] == 12

    assert len(audit) == 4
    assert summary["run_out_events"] == 4
    assert summary["events_without_fielder_records"] == 1
    assert summary["named_fielder_involvements"] == 6
