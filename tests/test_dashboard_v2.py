"""Exercise the corrected historical pilot and V2 navigation."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.dashboard_data_v1 import load_catalog
from app.dashboard_data_v2 import CorrectedPilotProvider, corrected_example
from crickpredict.fantasy.intelligence import NON_BOWLER

ENTRY = Path(__file__).resolve().parents[1] / "app" / "crickpredict_dashboard_v2.py"


def test_corrected_roles_and_csv_provenance():
    registry = load_catalog()[0]
    pilot = CorrectedPilotProvider().load(None, None, registry)
    roles = pilot.candidates.set_index("player_id")["fantasy_role"]
    assert roles["b4b99816"] == roles["d5130a30"] == "BAT"
    assert roles["afa7e784"] == "WK"
    assert pilot.source_kind == "historical_pilot_v2"
    assert "official" in pilot.assumptions.lower() and "illustrative" in pilot.assumptions
    context, exported = corrected_example(registry)
    assert context == pilot.context and b"fantasy_role" in exported


def test_v2_dashboard_end_to_end():
    app = AppTest.from_file(str(ENTRY), default_timeout=20).run()
    assert not app.exception
    next(button for button in app.button if button.label == "Load corrected pilot").click().run()
    assert app.session_state["active_match"].source_kind == "historical_pilot_v2"
    scores = app.session_state["predictions"].set_index("player_id")
    assert len(scores) == 22
    for player in ("b4b99816", "d5130a30", "afa7e784"):
        assert scores.loc[player, "scoring_scenario"] == NON_BOWLER
    app.radio(key="active_page").set_value("Player Predictions").run()
    assert app.get("download_button")
    assert any(tab.label == "Conditional intervals" for tab in app.tabs)
    app.radio(key="active_page").set_value("Fantasy Team Builder").run()
    next(button for button in app.button if button.label == "Optimize XI").click().run()
    optimized = app.session_state["selected_lineup"]["lineups"][0]
    assert len(optimized["players"]) == 11 and all(optimized["constraint_verification"].values())
    assert optimized["captain"] == "b4b99816"
    next(button for button in app.button if button.label == "Compare three lineups").click().run()
    assert len(app.session_state["alternatives"]["lineups"]) == 3
    app.radio(key="active_page").set_value("Model Analytics").run()
    assert any(metric.label == "Eligible observations" and metric.value == "3542" for metric in app.metric)
    assert any(tab.label == "Development validation" for tab in app.tabs)
    assert not app.exception
