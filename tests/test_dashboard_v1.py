from dataclasses import replace
from datetime import date
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.dashboard_data_v1 import (
    ARTIFACTS, DATA, CSVProvider, MatchContext, ManualProvider, PilotProvider,
    example_candidates, export_csv, illustrative_rules, load_catalog, load_predictor, optimize_match,
    score_match,
)
from scripts.persist_advanced_features_v2 import digest

ENTRY = Path(__file__).resolve().parents[1] / "app" / "crickpredict_dashboard_v1.py"


@pytest.fixture(scope="module")
def registry():
    return load_catalog()[0]


@pytest.fixture(scope="module")
def pilot(registry):
    return PilotProvider().load(None, None, registry)


@pytest.fixture
def manually_entered():
    context = MatchContext(date(2027, 3, 31), "Chennai Super Kings", "Gujarat Titans", "Example venue")
    rows = pd.DataFrame([
        {"player_id": "001", "player_name": "New Player", "team": context.team_one, "fantasy_role": "AR",
         "credits": 8.5, "availability_status": "nominated_substitute"},
        {"player_id": "002", "player_name": "Another Player", "team": context.team_two, "fantasy_role": "BOWL",
         "credits": 9, "availability_status": "confirmed_starting_xi"},
    ])
    return context, rows


@pytest.mark.parametrize("field,value,message", [
    ("player_id", "002", "unique player ID"),
    ("player_name", "", "outside the local registry"),
    ("fantasy_role", "", "official fantasy role"),
    ("team", "Other", "competing franchise"),
    ("credits", "", "positive finite credit cost"),
    ("activation_probability", 1.5, "within"),
])
def test_manual_validation(manually_entered, field, value, message):
    context, rows = manually_entered
    if field in rows:
        rows[field] = rows[field].astype(object)
    rows.loc[0, field] = value
    with pytest.raises(ValueError, match=message):
        ManualProvider().load(context, rows, {})


def test_csv_roundtrip_and_unknown_activation(manually_entered, registry):
    context, rows = manually_entered
    before = rows.copy()
    sample = ManualProvider().load(context, rows, {})
    loaded = CSVProvider().load(context, export_csv(rows), {})
    pd.testing.assert_frame_equal(loaded.candidates, sample.candidates)
    assert loaded.source_kind == "csv" and sample.source_kind == "manual"
    assert loaded.received_at.tzinfo is not None
    assert loaded.candidates["player_id"].tolist() == ["001", "002"]
    assert np.isnan(loaded.candidates.loc[0, "activation_probability"])
    assert loaded.candidates.loc[1, "activation_probability"] == 1
    with pytest.raises(ValueError, match="Upload"):
        CSVProvider().load(context, b"", {})
    with pytest.raises(ValueError, match="two different"):
        replace(context, team_two=context.team_one)
    with pytest.raises(ValueError, match="toss decision"):
        replace(context, toss_decision="Bat")
    with pytest.raises(ValueError, match="selection and calibration"):
        replace(context, match_date=date(2023, 3, 31))
    pd.testing.assert_frame_equal(rows, before)
    example_context, example = example_candidates(registry)
    assert len(CSVProvider().load(example_context, example, registry).candidates) == 22


def test_prediction_export_preserves_numeric_negatives():
    data = pd.DataFrame({"player_name": ["=SUM(1,2)"], "conditional_expected_points": [-5.25]})
    roundtrip = pd.read_csv(BytesIO(export_csv(data)))
    assert roundtrip.loc[0, "conditional_expected_points"] == -5.25
    assert roundtrip.loc[0, "player_name"] == "'=SUM(1,2)"


def test_real_pipeline_scoring_modes_and_preservation(pilot):
    originals = [
        DATA / "player_match_stats.parquet", DATA / "advanced_feature_schema_v2.json",
        ARTIFACTS / "fantasy_v1" / "primary.joblib", ARTIFACTS / "optimizer_v1" / "synthetic_validation.json",
    ]

    def signatures():
        return [(path.stat().st_size, path.stat().st_mtime_ns,
                 digest(path) if path.suffix != ".parquet" else None) for path in originals]

    before = signatures()
    scores = score_match(load_predictor(), pilot)
    assert pilot.source_kind == "historical_pilot" and "hypothetical" in pilot.assumptions
    assert len(scores) == 22
    assert scores["scoring_scenario"].nunique() == 2
    unknown = scores["activation_probability"].isna()
    assert unknown.sum() == 1
    assert scores.loc[unknown, "participation_adjusted_expected_points"].isna().all()
    known = ~unknown
    np.testing.assert_allclose(scores.loc[known, "participation_adjusted_expected_points"],
                               scores.loc[known, "activation_probability"] * scores.loc[known, "conditional_expected_points"])
    rules = illustrative_rules()
    for mode in ("adjusted", "conditional"):
        result = optimize_match(scores, rules, mode=mode)
        assert result["status"] == "optimal"
        lineup = result["lineups"][0]
        assert len(lineup["players"]) == 11 and all(lineup["constraint_verification"].values())
        assert lineup["projected_points"] == lineup[
            "adjusted_projected_points" if mode == "adjusted" else "conditional_projected_points"
        ]
    assert optimize_match(scores, replace(rules, credit_budget=1))["status"] == "infeasible"
    assert signatures() == before


def test_streamlit_dashboard_and_demo():
    dashboard = AppTest.from_file(str(ENTRY), default_timeout=20).run()
    assert not dashboard.exception
    assert dashboard.sidebar.title[0].value == "CrickPredict"
    page = dashboard.radio(key="active_page")
    page.set_value("Player Predictions").run()
    assert any("Load the pilot" in element.value for element in dashboard.info)
    page.set_value("Match Centre").run()
    next(button for button in dashboard.button if button.label == "Generate player predictions").click().run()
    assert any("franchises and a venue" in element.value for element in dashboard.error)
    page.set_value("Overview").run()
    next(button for button in dashboard.button if button.label == "Load pilot demo").click().run()
    assert dashboard.session_state["active_match"].source_kind == "historical_pilot"
    assert any("22 candidates" in element.value for element in dashboard.success)

    page.set_value("Player Predictions").run()
    assert len(dashboard.dataframe[0].value) == 22
    assert any("Unknown activation" in element.value for element in dashboard.warning)
    assert dashboard.get("download_button")
    page.set_value("Fantasy Team Builder").run()
    next(button for button in dashboard.button if button.label == "Optimize lineup").click().run()
    assert dashboard.session_state["selected_lineup"]["status"] == "optimal"
    assert any(metric.label == "Adjusted projected points" for metric in dashboard.metric)
    page.set_value("Alternative Lineups").run()
    next(button for button in dashboard.button if button.label == "Generate alternatives").click().run()
    assert len(dashboard.session_state["alternatives"]["lineups"]) == 3
    page.set_value("Model Analytics").run()
    assert len(dashboard.dataframe) >= 3
    page.set_value("Player Explorer").run()
    selector = next(widget for widget in dashboard.selectbox if widget.label == "Registered player")
    # Pick an ID known to appear on the pilot rather than any registry-only player.
    player = dashboard.session_state["predictions"].iloc[0]["player_id"]
    selector.set_value(player).run()
    assert dashboard.dataframe
    assert not dashboard.exception
