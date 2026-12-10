"""IPL-wide integration with labelled smoke fixtures and dated squad data."""

from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.dashboard_data_v1 import load_catalog, load_predictor, optimize_match, illustrative_rules, export_csv
from app.dashboard_data_v3 import (
    FIXTURE_FIELDS, add_suggestions, apply_availability, candidate_match, load_squad_history, match_context,
    other_franchise_pilot, read_fixture_csv, score_ipl_match,
)
from crickpredict.fantasy.squads_v1 import (
    FRANCHISES, REFERENCE_FIELDS, SquadHistory, canonical_franchise, load_snapshot, read_snapshot_csv,
    save_snapshot,
)
from scripts.evaluate_frozen_fantasy_v1 import OUT, assert_frozen, read_json
from scripts.persist_advanced_features_v2 import digest

APP = Path(__file__).resolve().parents[1] / "app" / "crickpredict_dashboard_v3.py"


@pytest.fixture(scope="module")
def predictor():
    return load_predictor()


@pytest.fixture(scope="module")
def registry():
    return load_catalog()[0]


@pytest.fixture(scope="module")
def history():
    return load_squad_history()


@pytest.mark.parametrize("first,second", list(combinations(FRANCHISES, 2)),
                         ids=[f"{a} vs {b}" for a, b in combinations(FRANCHISES, 2)])
def test_prediction_and_milp_for_every_franchise_pair(first, second, predictor, registry, history):
    # Deliberately synthetic match and contest inputs. Both franchises include
    # prior registry identities plus cold starts to check both inference paths.
    context = match_context(date(2027, 4, 16), first, second, "Wankhede Stadium, Mumbai")
    hints = history.suggest(first, second, 2027, context.match_date)
    rows = []
    for index, team in enumerate((first, second)):
        known = hints.loc[hints["team"].eq(team), "player_id"].head(5).tolist()
        assert len(known) == 5
        for number, role in enumerate(["WK", "BAT", "BAT", "BAT", "AR", "AR", "BOWL", "BOWL", "BOWL", "BOWL", "BAT"]):
            pid = known[number] if number < len(known) else f"synthetic:{index}:{number}"
            rows.append({"player_id": pid, "player_name": f"Synthetic player {index}-{number}", "team": team,
                         "fantasy_role": role, "credits": 8, "availability_status": "confirmed_starting_xi"})
    draft = pd.DataFrame(rows)
    match = candidate_match(context, draft, registry, kind="synthetic_test",
                            assumptions="Hypothetical matchup and contest inputs for integration testing.")
    scored = score_ipl_match(predictor, match)
    assert match.source_kind == "synthetic_test"
    assert len(scored) == 22 and set(scored["team"]) == {first, second}
    assert np.isfinite(scored["conditional_expected_points"]).all()
    assert scored["player_id"].tolist() == draft["player_id"].tolist()
    optimized = optimize_match(scored, illustrative_rules())
    assert optimized["status"] == "optimal"
    assert len(optimized["lineups"][0]["players"]) == 11
    assert all(optimized["lineups"][0]["constraint_verification"].values())
    insufficient = optimize_match(scored.iloc[:5], illustrative_rules())
    assert insufficient["status"] == "infeasible"
    assert any("selectable players" in line for line in insufficient["diagnostics"])


@pytest.mark.parametrize("alias,expected", [
    ("Royal Challengers Bangalore", "Royal Challengers Bengaluru"), (" rcb ", "Royal Challengers Bengaluru"),
    ("Delhi Daredevils", "Delhi Capitals"), ("Kings XI Punjab", "Punjab Kings"), ("PBKS", "Punjab Kings"),
])
def test_franchise_aliases(alias, expected):
    assert canonical_franchise(alias) == expected


def test_conflated_and_defunct_franchises_are_rejected():
    with pytest.raises(ValueError, match="different"):
        match_context(date(2027, 4, 1), "Delhi Daredevils", "Delhi Capitals", "Example")
    for alias in ("Gujarat Lions", "Deccan Chargers"):
        with pytest.raises(ValueError, match="Unsupported"):
            canonical_franchise(alias)


def test_cutoff_and_last_known_team_account_for_transfers():
    frame = pd.DataFrame([
        ("a", "Transfer", "Kings XI Punjab", "2024-01-10"),
        ("a", "Transfer", "Delhi Daredevils", "2024-02-01"),
        ("a", "Transfer", "RCB", "2024-03-01"),
        ("b", "Same-day pick", "Punjab Kings", "2024-03-01"),
        ("c", "Future pick", "Punjab Kings", "2024-03-02"),
        ("d", "Prior teammate", "Punjab Kings", "2023-04-01"),
    ], columns=["player_id", "player_name", "team", "match_date"])
    history = SquadHistory(frame, "2027-01-01T00:00:00Z")
    prior = history.suggest("PBKS", "DC", 2024, date(2024, 1, 20)).set_index("player_id")
    assert prior.loc["a", "team"] == "Punjab Kings"
    after_transfer = history.suggest("PBKS", "Delhi Daredevils", 2024, date(2024, 3, 1)).set_index("player_id")
    assert after_transfer.loc["a", "team"] == "Delhi Capitals"
    assert set(after_transfer.index) == {"a", "d"}
    assert set(history.suggest("PBKS", "DC", 2024, date(2024, 3, 2))["player_id"]) == {"b", "d"}


def reference_fixture():
    return pd.DataFrame([
        ("2027", "Kings XI Punjab", "transfer", "Moving Player", "2027-02-20", "2027-03-01", "2027-04-01",
         "Synthetic reference for regression testing"),
        ("2027", "Delhi Daredevils", "transfer", "Moving Player", "2027-03-29", "2027-04-01", "",
         "Synthetic reference for regression testing"),
        ("2027", "DC", "cold", "New Player", "2027-04-02", "2027-04-01", "",
         "Synthetic reference for regression testing"),
    ], columns=REFERENCE_FIELDS)


def test_reference_versions_effectivity_and_cold_start(tmp_path):
    frame = reference_fixture()
    with pytest.raises(ValueError, match="checked"):
        read_snapshot_csv(export_csv(frame), attested=False)
    snapshot = read_snapshot_csv(export_csv(frame), attested=True)
    path = save_snapshot(snapshot, tmp_path)
    expected = path.read_bytes()
    reordered = read_snapshot_csv(export_csv(frame.iloc[::-1]), attested=True)
    assert save_snapshot(reordered, tmp_path) == path
    assert expected == path.read_bytes()
    restored = load_snapshot(path)
    assert restored.retrieved_at == snapshot.retrieved_at
    history = SquadHistory(pd.DataFrame({
        "player_id": ["transfer"], "player_name": ["Moving Player"],
        "team": ["PBKS"], "match_date": ["2024-01-01"],
    }), "2027-01-15T00:00:00Z")
    previous = history.suggest("PBKS", "DC", 2027, date(2027, 3, 20), reference=restored)
    assert previous.set_index("player_id").loc["transfer", "team"] == "Punjab Kings"
    updated = history.suggest("PBKS", "DC", 2027, date(2027, 4, 2), reference=restored).set_index("player_id")
    assert list(updated.index) == ["transfer"]
    assert updated.loc["transfer", "team"] == "Delhi Capitals"
    complete = history.suggest("PBKS", "DC", 2027, date(2027, 4, 3), reference=restored)
    assert set(complete["player_id"]) == {"transfer", "cold"}
    draft = add_suggestions(pd.DataFrame(columns=["player_id", "player_name", "team"]), complete)
    assert draft["fantasy_role"].isna().all() and draft["credits"].isna().all()
    assert draft["activation_probability"].isna().all()


def test_conflicting_snapshot_is_rejected():
    frame = reference_fixture()
    frame.loc[0, "effective_until"] = "2027-04-03"
    with pytest.raises(ValueError, match="Overlapping"):
        read_snapshot_csv(export_csv(frame), attested=True)


def test_candidate_inputs_and_bulk_statuses(registry):
    context, draft = other_franchise_pilot()
    missing = draft.assign(credits=np.nan)
    with pytest.raises(ValueError, match="positive finite credit cost"):
        candidate_match(context, missing, registry)
    old = draft.copy()
    confirmed = ["4bd09374"]
    nominated = ["da934ee8", "9caf69a1"]
    updated = apply_availability(draft, confirmed, nominated).set_index("player_id")
    assert updated.loc["4bd09374", "availability_status"] == "confirmed_starting_xi"
    assert pd.isna(updated.loc["4bd09374", "activation_probability"])
    assert updated.loc["9caf69a1", "activation_probability"] == "0.65"
    assert updated.loc["da934ee8", "availability_status"] == "nominated_substitute"
    assert updated.loc["0a67aec0", "availability_status"] == "unavailable"
    pd.testing.assert_frame_equal(draft, old)


def test_fixture_csv_preserves_source_and_context():
    frame = pd.DataFrame([(
        "2027-04-02", "Mumbai Indians", "Royal Challengers Bangalore", "Example venue",
        "Synthetic schedule for regression testing", "MI", "field",
    )], columns=FIXTURE_FIELDS)
    result = read_fixture_csv(export_csv(frame))
    context, source = result[0]
    assert context.team_two == "Royal Challengers Bengaluru"
    assert context.toss_winner == "Mumbai Indians" and context.toss_decision == "Field"
    assert source.startswith("Synthetic")
    with pytest.raises(ValueError, match="duplicate match"):
        read_fixture_csv(export_csv(pd.concat([frame, frame], ignore_index=True)))


def test_v3_dashboard_workflow_via_apptest():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    assert not app.exception
    next(button for button in app.button if button.label == "Load MI–RCB example").click().run()
    next(button for button in app.button if button.label == "Load suggested squads").click().run()
    assert len(app.session_state["v3_loaded_suggestions"][1]) >= 22
    next(button for button in app.button if button.label == "Add selected squad candidates").click().run()
    draft = app.session_state["v3_draft"]
    assert len(draft) > 22 and draft["fantasy_role"].isna().any()
    next(button for button in app.button if button.label == "Generate optimized Fantasy XI").click().run()
    assert any("official fantasy role" in item.value for item in app.error)
    next(button for button in app.button if button.label == "Load MI–RCB example").click().run()
    next(button for button in app.button if button.label == "Generate optimized Fantasy XI").click().run()
    assert set(app.session_state["predictions"]["team"]) == {"Mumbai Indians", "Royal Challengers Bengaluru"}
    result = app.session_state["selected_lineup"]
    assert result["status"] == "optimal"
    assert result["lineups"][0]["projected_points"] == pytest.approx(693.722528, abs=.0001)
    app.radio(key="active_page").set_value("Fantasy Team Builder").run()
    assert any(element.value == "Franchise distribution" for element in app.subheader)
    assert not app.exception


def test_frozen_evaluation_artifacts_remain_intact():
    manifest = OUT / "manifest.json"
    assert_frozen(read_json(manifest))
    assert digest(manifest) == read_json(OUT / "evaluation.json")["frozen_manifest_sha256"]
