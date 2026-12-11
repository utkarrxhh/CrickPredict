"""IPL-wide CrickPredict workspace with dated squad references."""

from datetime import date
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app import crickpredict_dashboard_v1 as legacy
from app import crickpredict_dashboard_v2 as premium
from app.dashboard_data_v1 import (
    FIRST_PREDICTION_DATE, MAX_CANDIDATES, empty_candidates, export_csv, illustrative_rules,
    optimize_match, read_candidate_csv, runtime_data,
)
from app.dashboard_data_v3 import (
    FIXTURE_FIELDS, REFERENCES, add_suggestions, apply_availability, candidate_match, load_squad_history,
    match_context, other_franchise_pilot, read_fixture_csv, score_ipl_match,
)
from crickpredict.fantasy.squads_v1 import (
    FRANCHISES, REFERENCE_FIELDS, canonical_franchise, load_snapshot, read_snapshot_csv, save_snapshot,
)

ASSETS = Path(__file__).with_name("assets_v2")
V3_STYLE = Path(__file__).with_name("dashboard_v3.css")
historical_squads = st.cache_resource(show_spinner=False)(load_squad_history)
non_default_pilot = st.cache_data(show_spinner=False)(other_franchise_pilot)


def use_match_defaults(context):
    st.session_state.v3_match_defaults = context
    st.session_state.v3_context_revision = st.session_state.get("v3_context_revision", 0) + 1


def load_example(data=None):
    context, draft = non_default_pilot(data)
    use_match_defaults(context)
    st.session_state.update({
        "active_page": "Match Centre",
        "v3_scope": (context.team_one, context.team_two, context.match_date),
        "v3_draft": draft, "v3_source": "MI–RCB illustrative pilot",
        "v3_assumptions": (
            "Historical match context and identities from 11 April 2024. Roles, credits, availability and "
            "activation probabilities are illustrative contest inputs."
        ),
    })
    st.session_state.v3_generation = st.session_state.get("v3_generation", 0) + 1
    st.session_state.pop("v3_loaded_suggestions", None)
    st.session_state.pop("v3_edited_draft", None)
    st.session_state.pop("v3_fixture_source", None)


def overview():
    st.html("""
    <section class="cp-banner">
      <p class="cp-kicker">IPL FANTASY WORKSPACE</p>
      <h1>CrickPredict</h1>
      <p>Build a match pool from dated squad references or prior appearances, then predict and optimize with your contest inputs.</p>
    </section>
    """)
    cards = st.columns(3)
    cards[0].metric("IPL franchises", 10)
    cards[1].metric("Unique match pairings", 45)
    cards[2].metric("Numerical features", 160)
    with st.container(border=True):
        st.subheader("Try Mumbai Indians vs Royal Challengers Bengaluru")
        st.write("Open a historical match with illustrative contest inputs, then generate fresh projections.")
        st.button("Load MI–RCB example", type="primary", on_click=load_example, args=(runtime_data(),))
    st.caption("Match Centre also accepts manual inputs, candidate CSVs and user-verified squad references.")


def sync_scope(first, second, day):
    scope = (first, second, day)
    if st.session_state.get("v3_scope") == scope:
        return
    st.session_state.update({
        "v3_scope": scope, "v3_draft": empty_candidates(), "v3_source": "Manual candidate pool",
        "v3_assumptions": "", "v3_generation": st.session_state.get("v3_generation", 0) + 1,
    })
    st.session_state.pop("v3_loaded_suggestions", None)
    st.session_state.pop("v3_edited_draft", None)


def replace_draft(draft):
    st.session_state.v3_draft = draft
    st.session_state.v3_generation += 1
    st.session_state.pop("v3_edited_draft", None)
    st.rerun()


def reference_source():
    with st.expander("Import or select a verified squad reference"):
        st.caption(
            "Only publication dates strictly before the match date qualify. The effective interval includes "
            "its start and excludes its end. Leave the end blank for an open assignment."
        )
        st.download_button("Download squad reference template",
                           export_csv(pd.DataFrame(columns=REFERENCE_FIELDS)),
                           "crickpredict_squad_reference_template.csv", "text/csv")
        uploaded = st.file_uploader("Source-attributed squad CSV", type="csv", key="v3_reference_upload")
        attested = st.checkbox("I checked the squad entries against their listed sources")
        if st.button("Save immutable squad reference", disabled=uploaded is None):
            try:
                reference = read_snapshot_csv(uploaded.getvalue(), attested=attested)
                saved = save_snapshot(reference, REFERENCES)
                st.success(f"Saved reference {saved.stem[:22]}…")
            except (ValueError, OSError) as error:
                st.error(str(error))
        paths = sorted(REFERENCES.glob("squad_v1_*.json"))
        chosen = st.selectbox("Squad reference version", [None, *paths],
                              format_func=lambda path: path.stem[:24] + "…" if path else "Historical suggestions only")
        if chosen is not None:
            try:
                reference = load_snapshot(chosen)
            except (ValueError, OSError, KeyError, TypeError) as error:
                st.error(f"Cannot use the squad reference: {error}")
            else:
                st.caption(f"User-verified sources · Imported locally {reference.retrieved_at}")
                return reference
    return None


def choose_suggestions(first, second, season, day, reference):
    signature = (first, second, day, reference.identifier if reference else None)
    if st.button("Load suggested squads", disabled=not first or not second):
        try:
            table = historical_squads(runtime_data()).suggest(first, second, season, day, reference=reference)
            st.session_state.v3_loaded_suggestions = (signature, table)
            st.session_state.v3_suggestion_revision = st.session_state.get("v3_suggestion_revision", 0) + 1
        except ValueError as error:
            st.error(str(error))
    saved = st.session_state.get("v3_loaded_suggestions")
    if saved is None or signature != saved[0]:
        return
    suggestions = saved[1]
    if suggestions.empty:
        st.info("No squad suggestions are available before this date. Import a reference or add candidates manually.")
        return
    st.caption(
        "Historical appearances are roster hints. Review transfers and current squad membership before adding players. "
        "Imported references are user-verified and can be partial."
    )
    view = suggestions.assign(add=True)
    selection = st.data_editor(
        view, key=f"v3_suggestions_{st.session_state.v3_suggestion_revision}", hide_index=True,
        width="stretch", height=290, disabled=[column for column in view if column != "add"],
        column_order=["add", "player_name", "team", "source_kind", "known_on", "source_season", "source", "retrieved_at"],
        column_config={
            "add": st.column_config.CheckboxColumn("Add"), "player_name": "Player",
            "source_kind": "Provenance", "known_on": "Last seen or published", "retrieved_at": "Loaded at",
        },
    )
    if st.button("Add selected squad candidates", disabled=not selection["add"].any()):
        return selection.loc[selection["add"]]
    return None


def merge_suggestions(draft, selected, reference):
    if selected is not None:
        try:
            updated = add_suggestions(draft, selected)
            if len(updated) > MAX_CANDIDATES:
                raise ValueError(f"Limit the candidate pool to {MAX_CANDIDATES} players.")
            if len(updated) == len(draft):
                st.info("The selected players are already in your draft.")
                return
            st.session_state.v3_source = "Squad-assisted candidate pool"
            imported = selected["source_kind"].eq("User-verified reference")
            historical = selected["source_kind"].eq("Historical appearance")
            notes = [st.session_state.v3_assumptions] if st.session_state.v3_assumptions else []
            if historical.any():
                note = "Historical suggestions use appearances strictly before this date and require roster confirmation."
                if note not in st.session_state.v3_assumptions:
                    notes.append(note)
            if imported.any():
                note = f"Includes user-verified reference {reference.identifier[:20]}… imported {reference.retrieved_at}."
                if note not in st.session_state.v3_assumptions:
                    notes.append(note)
            st.session_state.v3_assumptions = " ".join(notes)
            replace_draft(updated)
        except ValueError as error:
            st.error(str(error))


def candidate_grid(teams, registry):
    with st.expander("Import candidate CSV or add a registered player"):
        st.download_button("Download MI–RCB candidate example", export_csv(non_default_pilot(runtime_data())[1]),
                           "crickpredict_mi_rcb_example.csv", "text/csv")
        uploaded = st.file_uploader("Candidate inputs CSV", type="csv", key="v3_candidate_upload")
        if st.button("Replace draft with candidate CSV", disabled=uploaded is None):
            try:
                draft = read_candidate_csv(uploaded.getvalue())
                if "team" in draft:
                    draft["team"] = draft["team"].map(canonical_franchise)
                if not set(draft) <= set(empty_candidates()) or len(draft) > MAX_CANDIDATES:
                    raise ValueError("Candidate CSV columns or row count are outside the accepted format.")
                st.session_state.v3_source = "Manually supplied candidate CSV"
                st.session_state.v3_assumptions = "Roles, credits and availability were supplied by the uploader."
                replace_draft(draft.reindex(columns=empty_candidates().columns))
            except ValueError as error:
                st.error(str(error))
        additions = st.multiselect(
            "Registered players", sorted(registry, key=lambda player: registry[player].casefold()),
            format_func=lambda player: f"{registry[player]} · {player}", key="v3_registered_players",
        )
        add_registered = st.button("Add registered players", disabled=not additions)

    editor_key = f"v3_candidates_{st.session_state.v3_generation}"
    if editor_key not in st.session_state and "v3_edited_draft" in st.session_state:
        st.session_state.v3_draft = st.session_state.v3_edited_draft
    drafts = st.data_editor(
        st.session_state.v3_draft, key=editor_key, hide_index=True, num_rows="dynamic", width="stretch",
        column_config={
            "player_id": st.column_config.TextColumn("Player ID"), "player_name": st.column_config.TextColumn("Player name"),
            "team": st.column_config.SelectboxColumn("Franchise", options=teams),
            "fantasy_role": st.column_config.SelectboxColumn("Official role", options=legacy.ROLES),
            "credits": st.column_config.NumberColumn("Credits", min_value=0.01, format="%.2f"),
            "availability_status": st.column_config.SelectboxColumn("Availability", options=legacy.STATUSES),
            "activation_probability": st.column_config.NumberColumn("Activation probability", min_value=0.0,
                                                                    max_value=1.0, format="%.2f"),
            "locked": st.column_config.CheckboxColumn("Mandatory", default=False),
            "excluded": st.column_config.CheckboxColumn("Excluded", default=False),
        },
    )
    st.session_state.v3_edited_draft = drafts.copy()
    if add_registered:
        added = set(drafts["player_id"])
        rows = pd.DataFrame([{"player_id": player, "player_name": registry[player], "availability_status": "unconfirmed"}
                             for player in additions if player not in added])
        if len(drafts) + len(rows) > MAX_CANDIDATES:
            st.error(f"Limit the candidate pool to {MAX_CANDIDATES} players.")
        elif not rows.empty:
            replace_draft(pd.concat([drafts, rows], ignore_index=True))
    return drafts


def availability_controls(draft, teams):
    with st.expander("Bulk set confirmed XI and substitutes"):
        st.caption("Replaces confirmed and substitute selections for this draft. Enter uncertain activation probabilities in the candidate table.")
        ids = {}
        for idx, team in enumerate(teams):
            rows = draft.loc[draft["team"].eq(team) & draft["player_id"].notna()].drop_duplicates("player_id")
            names = rows.set_index("player_id")["player_name"].to_dict()
            for suffix, status, limit in (
                ("confirmed", "confirmed_starting_xi", 11), ("substitutes", "nominated_substitute", None),
            ):
                ids[idx, suffix] = st.multiselect(
                    f"{team} · {suffix}", list(names),
                    format_func=lambda pid, names=names: f"{names[pid]} · {pid}",
                    default=rows.loc[rows["availability_status"].eq(status), "player_id"].tolist(),
                    max_selections=limit, key=f"v3_{idx}_{suffix}_{st.session_state.v3_generation}",
                )
        if st.button("Apply playing XI and substitutes", disabled=not len(draft)):
            try:
                confirmed = [pid for (_, kind), values in ids.items() if kind == "confirmed" for pid in values]
                substitutes = [pid for (_, kind), values in ids.items() if kind == "substitutes" for pid in values]
                replace_draft(apply_availability(draft, confirmed, substitutes))
            except ValueError as error:
                st.error(str(error))


def analyze(context, draft, registry, optimize):
    try:
        fixture_source = st.session_state.get("v3_fixture_source")
        assumptions = st.session_state.v3_assumptions
        if fixture_source and fixture_source[0] == context:
            assumptions = f"{assumptions} Fixture source: {fixture_source[1]}. Loaded locally {fixture_source[2]}.".strip()
        match = candidate_match(context, draft, registry, source=st.session_state.v3_source,
                                assumptions=assumptions)
        with st.spinner("Generating projections…"):
            scores = score_ipl_match(legacy.predictor_resource(), match)
        rules = st.session_state.get("contest_rules", illustrative_rules())
        st.session_state.update({"active_match": match, "predictions": scores, "contest_mode": "adjusted",
                                 "contest_pool": scores, "contest_rules": rules})
        for key in ("selected_lineup", "alternatives", "v2_mandatory", "v2_excluded"):
            st.session_state.pop(key, None)
        st.success(f"Generated predictions for {len(scores)} candidates.")
        if optimize:
            result = optimize_match(scores, rules, mode="adjusted")
            st.session_state.selected_lineup = result
    except (ValueError, OSError) as error:
        st.error(str(error))


def fixture_schedule(years):
    with st.expander("Load a fixture from CSV"):
        st.download_button("Download fixture CSV template", export_csv(pd.DataFrame(columns=FIXTURE_FIELDS)),
                           "crickpredict_fixture_template.csv", "text/csv")
        upload = st.file_uploader("Fixture schedule CSV", type="csv", key="v3_fixture_upload")
        if upload is None:
            return
        try:
            entries = read_fixture_csv(upload.getvalue())
        except ValueError as error:
            st.error(str(error))
            return

        def describe(index):
            match, _ = entries[index]
            return f"{match.match_date} · {match.team_one} v {match.team_two} · {match.venue}"

        selected = st.selectbox("Fixture in uploaded schedule", range(len(entries)), format_func=describe)
        context, source = entries[selected]
        st.caption(f"Source supplied with CSV · {source}")
        if st.button("Use selected fixture"):
            season = context.match_date.year
            if season not in years:
                st.error("The imported fixture is outside the available season selector.")
                return
            use_match_defaults(context)
            st.session_state.v3_fixture_source = (context, source, datetime.now(timezone.utc).isoformat())


def match_centre(squad_provider=reference_source):
    st.title("Match Centre")
    st.button("Load MI–RCB example", on_click=load_example, args=(runtime_data(),))
    years = list(range(FIRST_PREDICTION_DATE.year, date.today().year + 3))
    fixture_schedule(years)
    preset = st.session_state.get("v3_match_defaults")
    revision = st.session_state.get("v3_context_revision", 0)
    config = st.columns(3)
    first = config[0].selectbox("First franchise", FRANCHISES, index=FRANCHISES.index(preset.team_one) if preset else None,
                                key=f"v3_first_{revision}")
    second = config[1].selectbox("Second franchise", FRANCHISES, index=FRANCHISES.index(preset.team_two) if preset else None,
                                 key=f"v3_second_{revision}")
    season = config[2].selectbox("IPL season", years, index=years.index(preset.match_date.year if preset else date.today().year),
                                 key=f"v3_season_{revision}")
    season_start, season_end = date(season, 1, 1), date(season, 12, 31)
    details = st.columns(2)
    initial_date = preset.match_date if preset and preset.match_date.year == season else min(
        max(date.today(), season_start), season_end,
    )
    day = details[0].date_input("Match date", value=initial_date,
                               min_value=season_start, max_value=season_end, key=f"v3_date_{revision}_{season}")
    registry, _, venues = legacy.catalog()
    if preset and preset.venue not in venues:
        venues = [*venues, preset.venue]
    venue = details[1].selectbox("Venue", venues, index=venues.index(preset.venue) if preset else None,
                                 accept_new_options=True, key=f"v3_venue_{revision}")
    teams = list(dict.fromkeys(team for team in (first, second) if team))
    if first and first == second:
        st.warning("Choose two different IPL franchises.")
    with st.expander("Optional toss context"):
        toss = st.selectbox("Toss winner", teams,
                            index=teams.index(preset.toss_winner) if preset and preset.toss_winner in teams else None,
                            key=f"v3_toss_{revision}")
        decisions = ("Bat", "Field")
        decision = st.selectbox("Toss decision", decisions,
                                index=decisions.index(preset.toss_decision) if preset and preset.toss_decision else None,
                                key=f"v3_toss_decision_{revision}")
        st.caption("Toss is displayed as match context.")
    sync_scope(first, second, day)
    reference = squad_provider()
    selected_suggestions = choose_suggestions(first, second, season, day, reference)

    st.subheader("Candidate pool")
    st.caption("Review teams, set official roles and credits, and supply activation probabilities when known.")
    draft = candidate_grid(teams, registry)
    merge_suggestions(draft, selected_suggestions, reference)
    availability_controls(draft, teams)
    left, right = st.columns(2)
    predict = left.button("Generate player predictions")
    optimize = right.button("Generate optimized Fantasy XI", type="primary")
    if predict or optimize:
        try:
            if not first or not second:
                raise ValueError("Choose two competing IPL franchises.")
            context = match_context(day, first, second, (venue or "").strip(), toss or "", decision or "")
            # Store current edits so switching pages or using the other action does not lose them.
            st.session_state.v3_draft = draft.copy()
            st.session_state.v3_generation += 1
            st.session_state.pop("v3_edited_draft", None)
            analyze(context, draft, registry, optimize)
        except ValueError as error:
            st.error(str(error))
    result = st.session_state.get("selected_lineup")
    if result and st.session_state.active_match.context.match_date == day and {
        st.session_state.active_match.context.team_one, st.session_state.active_match.context.team_two,
    } == {first, second}:
        legacy.diagnostics(result)
        if result["lineups"]:
            slot = result["lineups"][0]
            st.metric("Optimized projected points", f"{slot['projected_points']:.2f}")
            st.caption("Open Fantasy Team Builder to inspect the selected players and constraints.")


def franchise_chart(counts, size):
    rows = pd.DataFrame({"Franchise": list(counts), "Players": list(counts.values())})
    chart = alt.Chart(rows).encode(
        y=alt.Y("Franchise:N", sort=None, title=None, axis=alt.Axis(labelLimit=140)),
        x=alt.X("Players:Q", scale=alt.Scale(domain=[0, size]), axis=alt.Axis(tickMinStep=1)),
        tooltip=["Franchise", "Players"],
    )
    bars = chart.mark_bar(color=premium.TEAL, size=23, cornerRadiusEnd=4)
    labels = chart.mark_text(align="right", dx=-8, color="#ffffff", fontWeight="bold").encode(text="Players:Q")
    st.altair_chart((bars + labels).properties(height=max(116, len(rows) * 44)), width="stretch")


def lineup_view(lineup, mode):
    premium.cricket_ground(lineup)
    cards = st.columns(3)
    cards[0].metric(f"{mode.capitalize()} projected points", f"{lineup['projected_points']:.2f}")
    cards[1].metric("Credits used", f"{lineup['credits_used']:.2f}")
    cards[2].metric("Credits remaining", f"{lineup['credits_remaining']:.2f}")
    players = pd.DataFrame(lineup["players"])
    st.caption(" · ".join(f"{role} {count}" for role, count in lineup["role_distribution"].items()))
    st.subheader("Franchise distribution")
    franchise_chart(lineup["franchise_distribution"], len(players))
    with st.expander("Lineup details and constraint checks"):
        st.dataframe(players[["player_name", "team", "fantasy_role", "credits", "availability_status",
                              "activation_probability", "projected_points_contribution", "multiplier"]],
                     hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame(list(lineup["constraint_verification"].items()), columns=["Constraint", "Passed"]),
                     hide_index=True, width="stretch")


def builder():
    st.title("Fantasy Team Builder")
    predictions = premium.require_predictions()
    if predictions is None:
        return
    legacy.availability_summary(predictions)
    premium.contest_form(predictions)
    result = st.session_state.get("selected_lineup")
    if result is None:
        return
    legacy.diagnostics(result)
    if result["lineups"]:
        lineup_view(result["lineups"][0], result["mode"])
        st.caption("Projected points are model estimates. Player intervals do not measure joint lineup uncertainty.")
        if st.button("Compare three lineups"):
            rules = st.session_state.contest_rules
            st.session_state.alternatives = optimize_match(st.session_state.contest_pool, rules, mode=result["mode"],
                                                           count=3, minimum_difference=min(2, rules.lineup_size))
        if st.session_state.get("alternatives"):
            alternatives = st.session_state.alternatives
            st.subheader("Alternative comparison")
            legacy.diagnostics(alternatives)
            st.dataframe(pd.DataFrame([
                {"Lineup": i, "Projected points": row["projected_points"], "Credits": row["credits_used"]}
                for i, row in enumerate(alternatives["lineups"], 1)
            ]), hide_index=True, width="stretch")


def main(*, squad_provider=reference_source, hosted=False):
    st.set_page_config(page_title="CrickPredict · IPL Squad Workspace",
                       page_icon=str(ASSETS / "crickpredict_mark_v2.png"), layout="wide")
    st.html(ASSETS / "dashboard_v2.css")
    st.html(V3_STYLE)
    st.logo(str(ASSETS / "crickpredict_mark_v2.png"))
    st.sidebar.title("CrickPredict")
    page = st.sidebar.radio("Workspace", legacy.PAGES, key="active_page", label_visibility="collapsed")
    st.sidebar.divider()
    if hosted:
        st.sidebar.markdown(
            "Historical data: [Cricsheet IPL](https://cricsheet.org/matches/) and "
            "the [Cricsheet People Register](https://cricsheet.org/register/), "
            "under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). "
            "Credit: Cricsheet and its contributors."
        )
        st.sidebar.caption("Independent project. No affiliation with the IPL, Dream11 or Cricsheet.")
        st.info(
            "Fixtures and squads are historical or manually supplied. Predictions and lineups are "
            "illustrative. This app has no live feed for confirmed fixtures, squads or playing XIs."
        )
    else:
        st.sidebar.caption("Local workspace · Historical and user-supplied squad data")
    if page in ("Overview", "Match Centre", "Player Predictions", "Fantasy Team Builder"):
        premium.match_header()
    {
        "Overview": overview, "Match Centre": lambda: match_centre(squad_provider), "Player Predictions": premium.player_predictions,
        "Fantasy Team Builder": builder, "Alternative Lineups": legacy.alternatives,
        "Model Analytics": premium.analytics, "Player Explorer": legacy.explorer,
    }[page]()


if __name__ == "__main__":
    main()
