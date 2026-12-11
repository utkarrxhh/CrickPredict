"""Versioned local Streamlit entry point for CrickPredict."""

from datetime import date
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.dashboard_data_v1 import (
    CSVProvider, FIRST_PREDICTION_DATE, MAX_CANDIDATES, ROLES, STATUSES,
    ManualProvider, MatchContext, PilotProvider, empty_candidates, example_candidates, export_csv,
    illustrative_rules, load_catalog, load_player_form, load_predictor, optimize_match, read_reports, runtime_artifacts, runtime_data, score_match,
)
from crickpredict.fantasy.optimizer import ContestRules

PAGES = (
    "Overview", "Match Centre", "Player Predictions", "Fantasy Team Builder",
    "Alternative Lineups", "Model Analytics", "Player Explorer",
)
PREDICTION_COLUMNS = {
    "player_name": "Player", "player_id": "Player ID", "team": "Franchise",
    "fantasy_role": "Role", "availability_status": "Availability", "credits": "Credits",
    "conditional_expected_points": "Conditional mean",
    "activation_probability": "Activation probability", "participation_adjusted_expected_points": "Adjusted mean",
    "conditional_median": "Median", "conditional_p10": "P10", "conditional_p90": "P90",
    "prediction_interval_width": "Interval width", "rank": "Adjusted rank",
    "conditional_rank": "Conditional rank", "scoring_scenario": "Scoring scenario", "model_id": "Model",
}
POINT_CONFIG = {
    name: st.column_config.NumberColumn(label, format="%.2f")
    for name, label in PREDICTION_COLUMNS.items()
    if name in {"credits", "conditional_expected_points", "activation_probability",
                "participation_adjusted_expected_points", "conditional_median", "conditional_p10",
                "conditional_p90", "prediction_interval_width"}
}

_catalog = st.cache_data(show_spinner=False)(load_catalog)
_form_history = st.cache_data(show_spinner="Loading player form…")(load_player_form)
_evaluation_reports = st.cache_data(show_spinner=False)(read_reports)
_predictor_resource = st.cache_resource(show_spinner="Loading cached models and development history…")(load_predictor)


def catalog():
    return _catalog(runtime_data())


def form_history():
    return _form_history(runtime_data())


def evaluation_reports():
    return _evaluation_reports(runtime_artifacts())


def predictor_resource():
    return _predictor_resource(runtime_data(), runtime_artifacts())


@st.cache_data(show_spinner=False)
def pilot_template():
    return example_candidates(catalog()[0])


def provenance(match):
    context = match.context
    st.caption(
        f"{context.team_one} v {context.team_two} · {context.match_date:%d %b %Y} · {context.venue}"
    )
    st.caption(f"{match.source} · Received locally {match.received_at:%d %b %Y %H:%M UTC}")
    if match.assumptions:
        st.warning(match.assumptions)
    if context.toss_winner:
        toss = f"{context.toss_winner} · {context.toss_decision or 'decision pending'}"
        st.caption(f"Toss context only · {toss}")


def activate(match):
    with st.spinner("Generating player projections…"):
        predictions = score_match(predictor_resource(), match)
    st.session_state.active_match = match
    st.session_state.predictions = predictions
    st.session_state.pop("contest_pool", None)
    st.session_state.pop("selected_lineup", None)
    st.session_state.pop("alternatives", None)
    st.success(f"Generated predictions for {len(predictions)} candidates.")


def start_pilot():
    try:
        activate(PilotProvider().load(None, None, catalog()[0]))
    except (ValueError, OSError) as error:
        st.error(str(error))


def overview():
    st.html("""
    <section class="cp-hero">
      <p class="cp-label">IPL FANTASY ANALYSIS</p>
      <h1>CrickPredict</h1>
      <p>Set up a match, compare player projections and build a lineup within your contest constraints.</p>
    </section>
    """)
    columns = st.columns(3)
    columns[0].metric("Development matches", "1,095")
    columns[1].metric("Numerical features", "160")
    columns[2].metric("Scoring scenarios", "2")
    left, right = st.columns((3, 2))
    with left:
        with st.container(border=True):
            st.subheader("Try the dashboard")
            st.write("Replay a historical match with hypothetical contest inputs and fresh model predictions.")
            if st.button("Load pilot demo", type="primary"):
                start_pilot()
    with right:
        with st.container(border=True):
            st.subheader("Your own match")
            st.write("Open Match Centre to enter a pool from the player registry or upload a candidate CSV.")
            st.caption("Local data and models · Manual availability · No live connection")
    if st.session_state.get("active_match") is not None:
        st.subheader("Active analysis")
        provenance(st.session_state.active_match)


def editable_pool(teams, registry):
    if "candidate_draft" not in st.session_state:
        st.session_state.candidate_draft = empty_candidates()
        st.session_state.draft_generation = 0
    entries = st.multiselect(
        "Find registered players", options=sorted(registry, key=lambda player: registry[player].casefold()),
        format_func=lambda player: f"{registry[player]} · {player}", key="registered_player_picker",
        placeholder="Search by player name",
    )
    grid = st.data_editor(
        st.session_state.candidate_draft, key=f"candidate_editor_{st.session_state.draft_generation}",
        hide_index=True, num_rows="dynamic", width="stretch",
        column_config={
            "player_id": st.column_config.TextColumn("Player ID"),
            "player_name": st.column_config.TextColumn("Player name"),
            "team": st.column_config.SelectboxColumn("Franchise", options=teams),
            "fantasy_role": st.column_config.SelectboxColumn("Official role", options=ROLES),
            "credits": st.column_config.NumberColumn("Credits", min_value=0.01, format="%.2f"),
            "availability_status": st.column_config.SelectboxColumn("Availability", options=STATUSES),
            "activation_probability": st.column_config.NumberColumn("Activation probability", min_value=0.0,
                                                                    max_value=1.0, format="%.2f"),
            "locked": st.column_config.CheckboxColumn("Mandatory", default=False),
            "excluded": st.column_config.CheckboxColumn("Excluded", default=False),
        },
    )
    if st.button("Add registered players", disabled=not entries):
        new_ids = [player for player in entries if player not in set(grid["player_id"])]
        if len(new_ids) + len(grid) > MAX_CANDIDATES:
            st.error(f"Limit the pool to {MAX_CANDIDATES} players.")
        elif new_ids:
            rows = pd.DataFrame([{"player_id": player, "player_name": registry[player]} for player in new_ids])
            st.session_state.candidate_draft = pd.concat([grid, rows], ignore_index=True)
            st.session_state.draft_generation += 1
            st.rerun()
    return grid


def match_centre():
    st.title("Match Centre")
    st.caption("Enter match context and the contest inputs you want the prediction engine to use.")
    registry, teams, venues = catalog()
    example, content = pilot_template()
    st.download_button("Download example candidate CSV", content, "crickpredict_example_candidates.csv",
                       "text/csv")
    st.caption(f"Example CSV · {example.team_one} v {example.team_two} · {example.match_date:%d %b %Y} · {example.venue}")
    inputs = st.columns(3)
    match_date = inputs[0].date_input("Match date", value=date.today(), min_value=FIRST_PREDICTION_DATE)
    left = inputs[1].selectbox("First franchise", teams, index=None)
    right = inputs[2].selectbox("Second franchise", teams, index=None)
    venue = st.selectbox("Venue", venues, index=None, accept_new_options=True)
    with st.expander("Toss context · optional"):
        options = list(dict.fromkeys(team for team in (left, right) if team))
        toss_winner = st.selectbox("Toss winner", options, index=None)
        toss_decision = st.selectbox("Toss decision", ["Bat", "Field"], index=None)
        st.caption("Toss is recorded as match context. The current models do not consume it.")
    source = st.radio("Candidate source", ("Manual entry", "CSV upload"), horizontal=True)
    st.caption("Supply official roles and credits. Leave activation blank when unknown for nominated or unconfirmed players.")
    if source == "Manual entry":
        candidates = editable_pool([team for team in (left, right) if team], registry)
        provider = ManualProvider()
    else:
        uploaded = st.file_uploader("Candidate CSV", type=["csv"], accept_multiple_files=False)
        candidates = uploaded.getvalue() if uploaded is not None else b""
        provider = CSVProvider()
    if st.button("Generate player predictions", type="primary"):
        try:
            match = MatchContext(match_date, left or "", right or "", (venue or "").strip(),
                                 toss_winner or "", toss_decision or "")
            activate(provider.load(match, candidates, registry))
            if source == "Manual entry":
                st.session_state.candidate_draft = candidates.copy()
                st.session_state.draft_generation += 1
        except (ValueError, OSError) as error:
            st.error(str(error))
    if st.session_state.get("active_match") is not None:
        st.subheader("Active analysis")
        provenance(st.session_state.active_match)


def active_predictions(page):
    st.title(page)
    predictions = st.session_state.get("predictions")
    if predictions is None:
        st.info("Load the pilot from Overview or submit a candidate pool in Match Centre.")
        return None
    provenance(st.session_state.active_match)
    return predictions


def availability_summary(frame):
    unknown = frame["activation_probability"].isna()
    unavailable = frame["availability_status"].eq("unavailable")
    st.caption(f"{int(unknown.sum())} unknown activation · {int(unavailable.sum())} unavailable")
    if unknown.any():
        names = ", ".join(frame.loc[unknown, "player_name"].astype(str))
        st.warning(f"Unknown activation: {names}. These players have no adjusted projection.")
    if unavailable.any():
        names = ", ".join(frame.loc[unavailable, "player_name"].astype(str))
        st.caption(f"Unavailable and excluded from lineups · {names}")


def player_predictions():
    predictions = active_predictions("Player Predictions")
    if predictions is None:
        return
    availability_summary(predictions)
    fields = st.columns(3)
    selected_team = fields[0].multiselect("Franchise filter", sorted(predictions["team"].unique()))
    selected_roles = fields[1].multiselect("Role filter", ROLES)
    selected_statuses = fields[2].multiselect("Availability filter", STATUSES)
    sort_name = st.selectbox("Sort by", ("Adjusted mean", "Conditional mean", "Median", "Player name"))
    sort_column = {
        "Adjusted mean": "participation_adjusted_expected_points",
        "Conditional mean": "conditional_expected_points", "Median": "conditional_median",
        "Player name": "player_name",
    }[sort_name]
    visible = predictions
    for name, values in (("team", selected_team), ("fantasy_role", selected_roles),
                         ("availability_status", selected_statuses)):
        if values:
            visible = visible.loc[visible[name].isin(values)]
    visible = visible.sort_values([sort_column, "player_id"], ascending=[sort_name == "Player name", True])
    if visible.empty:
        st.info("No players match the current filters.")
    st.dataframe(visible[list(PREDICTION_COLUMNS)].rename(columns=PREDICTION_COLUMNS),
                 hide_index=True, width="stretch",
                 column_config={PREDICTION_COLUMNS[name]: config for name, config in POINT_CONFIG.items()})
    st.download_button("Export visible predictions", export_csv(visible[list(PREDICTION_COLUMNS)]),
                       "crickpredict_predictions.csv", "text/csv")
    st.caption("P10, median and P90 are conditional on activation. Interval widths are constant within each scoring scenario.")


def rules_form(predictions):
    current = st.session_state.get("contest_rules", illustrative_rules())
    with st.form("contest_settings"):
        st.caption("Illustrative contest settings. Verify the rules for your contest.")
        setup = st.columns(3)
        size = setup[0].number_input("Lineup size", min_value=2, max_value=MAX_CANDIDATES, value=current.lineup_size)
        budget = setup[1].number_input("Credit budget", min_value=0.01, value=float(current.credit_budget), step=0.5)
        franchise = setup[2].number_input("Franchise cap", min_value=1, max_value=MAX_CANDIDATES,
                                          value=current.max_per_franchise)
        role_columns = st.columns(4)
        limits = {}
        for column, role in zip(role_columns, ROLES):
            low, high = current.role_limits[role]
            limits[role] = (
                column.number_input(f"{role} min", min_value=0, max_value=MAX_CANDIDATES, value=low),
                column.number_input(f"{role} max", min_value=0, max_value=MAX_CANDIDATES, value=high),
            )
        controls = st.columns(3)
        captain = controls[0].number_input("Captain multiplier", min_value=0.0,
                                           value=float(current.captain_multiplier), step=0.25)
        vice = controls[1].number_input("Vice-captain multiplier", min_value=0.0,
                                        value=float(current.vice_captain_multiplier), step=0.25)
        mode_label = controls[2].selectbox(
            "Projection basis", ("Participation-adjusted", "Conditional"),
            index=int(st.session_state.get("contest_mode") == "conditional"),
        )
        names = predictions.set_index("player_id")["player_name"].to_dict()
        mandatory = st.multiselect("Additional mandatory players", sorted(names), format_func=names.get)
        excluded = st.multiselect("Additional excluded players", sorted(names), format_func=names.get)
        submitted = st.form_submit_button("Optimize lineup", type="primary")
    if submitted:
        try:
            rules = ContestRules(version="dashboard_contest_v1", description="User-configured contest settings",
                                 lineup_size=size, credit_budget=budget, max_per_franchise=franchise,
                                 role_limits=limits, captain_multiplier=captain, vice_captain_multiplier=vice)
            pool = predictions.assign(locked=predictions["locked"] | predictions["player_id"].isin(mandatory),
                                      excluded=predictions["excluded"] | predictions["player_id"].isin(excluded))
            mode = "adjusted" if mode_label == "Participation-adjusted" else "conditional"
            result = optimize_match(pool, rules, mode=mode)
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state.contest_rules = rules
            st.session_state.contest_pool = pool
            st.session_state.contest_mode = mode
            st.session_state.selected_lineup = result
            st.session_state.pop("alternatives", None)


def diagnostics(result):
    if result["status"] != "optimal":
        st.warning(f"Solver status · {result['status']}")
    else:
        st.caption(f"Solver status · Optimal · {result['solver_seconds'] * 1000:.1f} ms")
    for message in result["diagnostics"]:
        st.error(message)
    with st.expander("Optimization assumptions"):
        for warning in result["warnings"]:
            st.write(warning)


def render_lineup(lineup, mode):
    slots = st.columns(3)
    slots[0].metric(f"{mode.capitalize()} projected points", f"{lineup['projected_points']:.2f}")
    slots[1].metric("Credits used", f"{lineup['credits_used']:.2f}")
    slots[2].metric("Credits remaining", f"{lineup['credits_remaining']:.2f}")
    players = pd.DataFrame(lineup["players"])
    names = players.set_index("player_id")["player_name"].to_dict()
    leadership = st.columns(2)
    leadership[0].caption("Captain")
    leadership[0].text(names[lineup["captain"]])
    leadership[1].caption("Vice-captain")
    leadership[1].text(names[lineup["vice_captain"]])
    display = ["player_name", "team", "fantasy_role", "credits", "availability_status",
               "activation_probability", "projected_points_contribution", "multiplier"]
    st.dataframe(players[display].rename(columns=PREDICTION_COLUMNS | {
        "projected_points_contribution": "Projected contribution", "multiplier": "Multiplier",
    }), hide_index=True, width="stretch")
    left, right = st.columns(2)
    for column, title, values in (
        (left, "By role", lineup["role_distribution"]), (right, "By franchise", lineup["franchise_distribution"]),
    ):
        with column:
            st.markdown(f"**{title}**")
            st.bar_chart(pd.DataFrame({"Group": list(values), "Players": list(values.values())}),
                         x="Group", y="Players", color="#24654b", height=180)
    with st.expander("Constraint verification"):
        st.dataframe(pd.DataFrame(list(lineup["constraint_verification"].items()),
                                  columns=["Constraint", "Passed"]), hide_index=True, width="stretch")


def builder():
    predictions = active_predictions("Fantasy Team Builder")
    if predictions is None:
        return
    availability_summary(predictions)
    rules_form(predictions)
    result = st.session_state.get("selected_lineup")
    if result is not None:
        diagnostics(result)
        if result["lineups"]:
            render_lineup(result["lineups"][0], result["mode"])
            st.caption("Projected points are model estimates. Realized match scores can differ.")


def alternatives():
    predictions = active_predictions("Alternative Lineups")
    if predictions is None:
        return
    st.caption("Each lineup is solved sequentially. Marginal player intervals do not quantify joint team uncertainty.")
    rules = st.session_state.get("contest_rules", illustrative_rules())
    pool = st.session_state.get("contest_pool", predictions)
    mode = st.session_state.get("contest_mode", "adjusted")
    st.caption(f"Using Team Builder settings · {rules.lineup_size} players · {rules.credit_budget:g} credits · {mode} projections")
    with st.form("alternatives_settings"):
        controls = st.columns(3)
        count = controls[0].number_input("Number of lineups", min_value=2, max_value=10, value=3)
        difference = controls[1].number_input("Minimum player replacements", min_value=1,
                                              max_value=rules.lineup_size, value=min(2, rules.lineup_size))
        exposure = controls[2].slider("Maximum player exposure (%)", min_value=0, max_value=100, value=100, step=5)
        exempt = st.checkbox("Exempt mandatory players from the exposure cap")
        submitted = st.form_submit_button("Generate alternatives", type="primary")
    if submitted:
        limits = exposure / 100
        if exempt:
            limits = {player: limits for player in pool.loc[~pool["locked"], "player_id"]}
        try:
            st.session_state.alternatives = optimize_match(
                pool, rules, mode=mode, count=count, minimum_difference=difference, max_exposure=limits,
            )
        except ValueError as error:
            st.error(str(error))
    result = st.session_state.get("alternatives")
    if result is None:
        return
    diagnostics(result)
    if not result["lineups"]:
        return
    names = predictions.set_index("player_id")["player_name"].to_dict()
    comparisons = pd.DataFrame([
        {"Lineup": index, "Projected points": lineup["projected_points"], "Credits": lineup["credits_used"],
         "Captain": names[lineup["captain"]], "Vice-captain": names[lineup["vice_captain"]],
         "Verified": all(lineup["constraint_verification"].values())}
        for index, lineup in enumerate(result["lineups"], 1)
    ])
    st.dataframe(comparisons, hide_index=True, width="stretch")
    numbered = st.selectbox("Inspect lineup", comparisons["Lineup"])
    render_lineup(result["lineups"][int(numbered) - 1], mode)
    exposures = pd.DataFrame([
        {"Player": names[player], "Appearances": used, "Cap": result["max_appearances"][player],
         "Share of generated lineups": used / len(result["lineups"])}
        for player, used in result["player_exposures"].items()
    ]).sort_values(["Appearances", "Player"], ascending=[False, True])
    st.subheader("Player exposure")
    st.caption("Appearance caps are based on the requested number of lineups.")
    st.dataframe(exposures, hide_index=True, width="stretch", column_config={
        "Share of generated lineups": st.column_config.NumberColumn(format="percent"),
    })


def metric_table(scores):
    columns = {
        "mae": "MAE", "rmse": "RMSE", "bias": "Bias", "spearman": "Spearman",
        "top5_precision": "Top-five precision", "top5_recall": "Top-five recall",
        "top5_realized_points": "Realized points per pick",
    }
    frame = pd.DataFrame.from_dict(scores, orient="index").rename(columns=columns)
    return frame[[column for column in columns.values() if column in frame]].rename_axis("Method").reset_index()


def analytics():
    st.title("Model Analytics")
    st.caption("Chronological development evaluation · 2024 outcomes · Final holdout reserved")
    performance, fantasy, manifest = evaluation_reports()
    tabs = st.tabs(["Fantasy accuracy", "Performance models", "Uncertainty & verification"])
    with tabs[0]:
        st.subheader("Fantasy prediction accuracy")
        metrics = metric_table(fantasy["comparison"]["2024"])
        st.dataframe(metrics, hide_index=True, width="stretch")
        st.altair_chart(
            alt.Chart(metrics).mark_bar(color="#24654b", cornerRadiusEnd=4).encode(
                x=alt.X("MAE:Q", title="Mean absolute error"),
                y=alt.Y("Method:N", sort="x", title=None), tooltip=["Method", "MAE", "RMSE", "Spearman"],
            ).properties(height=230), width="stretch",
        )
        st.caption("Component estimates cover a partial scoring target. Ranking and top-five metrics measure ordering, not projection error.")
    with tabs[1]:
        st.subheader("V1 and V2 performance models")
        target = st.selectbox("Performance target", list(performance["targets"]),
                              format_func=lambda name: name.removeprefix("target_").replace("_", " ").title())
        comparison = performance["targets"][target]["evaluation_2024"]
        st.dataframe(metric_table({
            "Saved V1": comparison["saved_v1_selected_2023"], "Retrained V1": comparison["retrained_v1"],
            "V2 challenger": comparison["v2_challenger"],
        }), hide_index=True, width="stretch")
    with tabs[2]:
        st.subheader("Predictive interval coverage")
        intervals = pd.DataFrame([
            {"Scenario": name, "Coverage": values["interval_metrics_2024"]["coverage"],
             "Average width": values["interval_metrics_2024"]["average_width"]}
            for name, values in fantasy["fitted_scenarios"].items()
        ])
        st.dataframe(intervals, hide_index=True, width="stretch", column_config={
            "Coverage": st.column_config.NumberColumn(format="percent"),
        })
        st.caption("P10–P90 intervals were calibrated on late 2023. Coverage can change in later seasons.")
        st.subheader("Global feature-group importance")
        scenario = st.selectbox("Importance scoring scenario", list(manifest["models"]))
        importance = manifest["models"][scenario]["importance_mae_increase"]
        st.bar_chart(pd.DataFrame({"Group": list(importance), "MAE increase": list(importance.values())}),
                     x="Group", y="MAE increase", color="#24654b")
        st.caption("Permutation importance on the late-2023 calibration block. It describes the model across players.")
        st.subheader("Automated regression baseline")
        st.metric("Passed in accepted Phase 4 verification", "118")
        st.caption("Regression checks cover software behavior. They do not measure predictive accuracy.")


def explorer():
    st.title("Player Explorer")
    st.caption("Historical player-match records from original training and validation matches.")
    registry, _, _ = catalog()
    history = form_history()
    available = [player for player in history["player_id"].unique() if player in registry]
    player = st.selectbox("Registered player", sorted(available, key=lambda pid: registry[pid].casefold()),
                          format_func=lambda pid: f"{registry[pid]} · {pid}", index=None)
    if player is None:
        st.info("Choose a player to review batting and bowling form.")
        return
    number = st.slider("Most recent matches", min_value=5, max_value=50, value=15)
    selection = history.loc[history["player_id"].eq(player)].tail(number)
    st.subheader(registry[player])
    cards = st.columns(3)
    cards[0].metric("Matches shown", len(selection))
    cards[1].metric("Batting runs", int(selection["batting_runs"].sum()))
    cards[2].metric("Credited wickets", int(selection["wickets_credited"].sum()))
    lines = st.columns(2)
    lines[0].line_chart(selection, x="match_date", y="batting_runs", color="#007d71", height=230)
    lines[1].line_chart(selection, x="match_date", y="wickets_credited", color="#99793e", height=230)
    st.dataframe(selection[["match_date", "team", "opponent", "batting_runs", "wickets_credited",
                            "legal_balls_bowled", "catches"]].sort_values("match_date", ascending=False),
                 hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="CrickPredict · IPL Fantasy Dashboard", page_icon="🏏", layout="wide")
    st.html(Path(__file__).with_name("dashboard_style_v1.css"))
    st.sidebar.title("CrickPredict")
    page = st.sidebar.radio("Dashboard", PAGES, key="active_page")
    st.sidebar.divider()
    st.sidebar.caption("Local workspace · Offline providers")
    if st.session_state.get("active_match") is not None:
        st.sidebar.caption(st.session_state.active_match.source)
    {
        "Overview": overview, "Match Centre": match_centre, "Player Predictions": player_predictions,
        "Fantasy Team Builder": builder, "Alternative Lineups": alternatives,
        "Model Analytics": analytics, "Player Explorer": explorer,
    }[page]()


if __name__ == "__main__":
    main()
