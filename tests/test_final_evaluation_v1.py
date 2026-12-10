"""Guard the chronology of the frozen evaluation without reopening outcomes."""

import json

import numpy as np
import pandas as pd
import pytest

from crickpredict.fantasy.intelligence import NON_BOWLER, PRIMARY
from scripts.evaluate_frozen_fantasy_v1 import (
    OUT, SCENARIOS, FormHistory, assert_frozen, digest, predictions_before_outcomes, random_summary,
)


def test_frozen_report_covers_original_reserved_scope():
    manifest = json.loads((OUT / "manifest.json").read_text())
    result = json.loads((OUT / "evaluation.json").read_text())
    assert_frozen(manifest)
    assert result["frozen_manifest_sha256"] == digest(OUT / "manifest.json")
    assert result["matches"] == 148 and result["eligible_rows"] == 3542
    assert len(result["date_batches"]) == 124
    assert sum(day["matches"] for day in result["date_batches"]) == 148
    assert sum(day["eligible_rows"] for day in result["date_batches"]) == 3542
    dates = [batch["date"] for batch in result["date_batches"]]
    assert dates == sorted(set(dates))
    assert set(result["scenarios"]) == set(SCENARIOS)
    for scenario in result["scenarios"].values():
        overall = scenario["overall"]
        lower, upper = scenario["confidence_intervals"]["metric_ci95"]["direct_v2"]["interval_coverage"]
        assert 0 <= lower <= overall["direct_v2"]["interval_coverage"] <= upper <= 1
        assert set(scenario["by_season"]) == {"2025", "2026"}
        assert sum(group["rows"] for group in scenario["by_experience"].values()) == 3542


def synthetic_days():
    days = pd.to_datetime(["2025-01-01", "2025-01-02"])
    return [
        (day, pd.DataFrame({"match_id": ids, "player_id": ["a"] * len(ids), "match_date": day}))
        for day, ids in zip(days, (["one", "two"], ["three"]))
    ]


def test_every_same_day_match_predicted_before_outcome_reads():
    blocks = synthetic_days()
    events = []
    dates = {match_id: day for day, frame in blocks for match_id in frame["match_id"]}

    def predict(day, frame):
        events.append(("predict", tuple(frame["match_id"])))
        return pd.concat([frame.assign(scenario=scenario) for scenario in SCENARIOS])

    def read(ids):
        ids = tuple(ids)
        events.append(("read", ids))
        return pd.DataFrame({
            "match_id": list(ids), "player_id": "a", "match_date": [dates[mid] for mid in ids],
            PRIMARY: 5.0, NON_BOWLER: 6.0,
        })

    def advance(day, ids, outcomes):
        events.append(("advance", tuple(ids)))
        assert outcomes["match_date"].eq(day).all()

    result = list(predictions_before_outcomes(blocks, predict, read, advance))
    assert [len(batch) for _, batch, _ in result] == [4, 2]
    assert events == [
        (action, ids) for ids in (("one", "two"), ("three",)) for action in ("predict", "read", "advance")
    ]
    with pytest.raises(ValueError, match="strictly increasing"):
        list(predictions_before_outcomes(blocks[::-1], predict, read, advance))


def test_walk_forward_form_uses_only_completed_dates():
    initial_day = pd.Timestamp("2022-01-01")
    history = pd.DataFrame({
        "match_id": ["a"], "player_id": ["p"], "match_date": initial_day, PRIMARY: 10, NON_BOWLER: 8,
    })
    form = FormHistory(history, ["a"])
    first = pd.Timestamp("2025-03-22")
    career, recent = form.predict(["p", "cold"], first)
    np.testing.assert_array_equal(career, [[10, 8], [10, 8]])
    np.testing.assert_array_equal(career, recent)
    completed = history.assign(match_id="b", match_date=first)
    completed[[PRIMARY, NON_BOWLER]] = [[40, 48]]
    form.update(first, completed)
    with pytest.raises(ValueError, match="Same-day"):
        form.predict(["p"], first)
    np.testing.assert_array_equal(form.predict(["p"], first + pd.Timedelta(days=1))[0], [[25, 28]])


def test_random_ranking_exact_expectation():
    sizes = [8, 12]
    frame = pd.DataFrame({"match_id": ["a"] * sizes[0] + ["b"] * sizes[1],
                          "actual": [*range(sizes[0]), *range(sizes[1])]})
    result = random_summary(frame)
    assert result["top5_precision"] == pytest.approx((5/8 + 5/12) / 2)
    assert result["top5_recall"] == result["top5_precision"]
    assert result["top5_realized_points"] == pytest.approx((3.5 + 5.5) / 2)
    assert result["spearman"] == 0
