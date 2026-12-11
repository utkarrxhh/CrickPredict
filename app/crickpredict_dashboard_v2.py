"""CrickPredict V2 night-match workspace."""

from datetime import date
from html import escape
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app import crickpredict_dashboard_v1 as previous
from app.dashboard_data_v1 import (
    runtime_artifacts, CSVProvider, FIRST_PREDICTION_DATE, MAX_CANDIDATES, ROLES, STATUSES,
    ManualProvider, MatchContext, export_csv, illustrative_rules, optimize_match,
)
from app.dashboard_data_v2 import CorrectedPilotProvider, corrected_example
from crickpredict.fantasy.intelligence import NON_BOWLER, PRIMARY
from crickpredict.fantasy.optimizer import ContestRules

ASSETS = Path(__file__).with_name("assets_v2")
LIME = "#769717"
TEAL = "#007d71"
POINT_FIELDS = previous.PREDICTION_COLUMNS
AVAILABILITY = {
    "confirmed_starting_xi": "Confirmed XI", "nominated_substitute": "Substitute",
    "unconfirmed": "Unconfirmed", "unavailable": "Unavailable",
}
SCENARIO_LABELS = {PRIMARY: "Bowler scenario", NON_BOWLER: "Non-bowler scenario"}
METHOD_LABELS = {
    "direct_v2": "Direct XGBoost V2", "historical_mean": "Historical mean",
    "recent_form": "Recent form", "v1_hgb_partial": "V1 partial score",
    "random_ranking": "Random ranking", "hgb_V1": "HistGradientBoosting V1",
    "hgb_V2": "HistGradientBoosting V2", "xgb_V1": "XGBoost V1", "xgb_V2": "XGBoost V2",
    "v1_components": "V1 partial score", "v1_v2_components": "Mixed V1/V2 partial score",
}
METRIC_DISPLAY = {
    **{name: st.column_config.NumberColumn(format="%.2f") for name in ("MAE", "RMSE", "Bias", "Realized points per pick")},
    "Spearman": st.column_config.NumberColumn(format="%.3f"),
    "Top-five precision": st.column_config.NumberColumn(format="percent"),
    "Top-five recall": st.column_config.NumberColumn(format="percent"),
}


@st.cache_data(show_spinner=False)
def example_file():
    return corrected_example(previous.catalog()[0])


def holdout_path():
    return runtime_artifacts() / "final_evaluation_v1"


@st.cache_data(show_spinner=False)
def holdout_report(path):
    return json.loads((path / "evaluation.json").read_text())


def match_header():
    match = st.session_state.get("active_match")
    if match is None:
        return
    context = match.context
    title = escape(f"{context.team_one}  v  {context.team_two}")
    detail = escape(f"{context.match_date:%d %b %Y} · {context.venue} · {match.source}")
    received = match.received_at.strftime("%d %b %Y %H:%M UTC")
    st.html(f'<section class="cp-match"><p class="cp-kicker">ACTIVE MATCH</p>'
            f'<h2>{title}</h2><p>{detail}</p><p>Received locally {received}</p></section>')
    if context.toss_winner:
        st.caption(f"Toss context only · {context.toss_winner} · {context.toss_decision or 'decision pending'}")
    if match.assumptions:
        st.warning(match.assumptions)


def activate(match):
    previous.activate(match)
    st.session_state.pop("contest_mode", None)
    st.session_state.pop("v2_mandatory", None)
    st.session_state.pop("v2_excluded", None)


def overview():
    st.html("""
    <section class="cp-banner">
      <p class="cp-kicker">IPL FANTASY WORKSPACE</p>
      <h1>CrickPredict</h1>
      <p>Compare player projections, inspect model uncertainty and optimize a contest-ready XI against your constraints.</p>
    </section>
    """)
    columns = st.columns(3)
    columns[0].metric("Development matches", "1,095")
    columns[1].metric("Final holdout matches", "148")
    columns[2].metric("Numerical features", "160")
    with st.container(border=True):
        st.subheader("Try the historical pilot")
        st.write("Chennai Super Kings and Gujarat Titans with illustrative contest inputs and fresh model predictions.")
        if st.button("Load corrected pilot", type="primary"):
            try:
                activate(CorrectedPilotProvider().load(None, None, previous.catalog()[0]))
                st.rerun()
            except (ValueError, OSError) as error:
                st.error(str(error))


def match_centre():
    st.title("Match Centre")
    registry, franchises, venues = previous.catalog()
    template, content = example_file()
    st.download_button("Download corrected example CSV", content, "crickpredict_pilot_v2.csv", "text/csv")
    st.caption(f"Example match · {template.team_one} v {template.team_two} · {template.match_date:%d %b %Y} · {template.venue}")
    dates, a, b = st.columns(3)
    day = dates.date_input("Match date", value=date.today(), min_value=FIRST_PREDICTION_DATE)
    first = a.selectbox("First franchise", franchises, index=None)
    second = b.selectbox("Second franchise", franchises, index=None)
    venue = st.selectbox("Venue", venues, index=None, accept_new_options=True)
    selected = list(dict.fromkeys(team for team in (first, second) if team))
    with st.expander("Optional toss context"):
        toss = st.selectbox("Toss winner", selected, index=None)
        decision = st.selectbox("Toss decision", ("Bat", "Field"), index=None)
        st.caption("Toss information is displayed as match context. The models do not consume it.")
    source = st.radio("Candidate source", ("Manual entry", "CSV upload"), horizontal=True)
    st.caption("Enter official contest roles and credits. Leave uncertain activation probabilities blank.")
    if source == "Manual entry":
        provider = ManualProvider()
        draft = previous.editable_pool(selected, registry)
    else:
        provider = CSVProvider()
        upload = st.file_uploader("Candidate CSV", type="csv")
        draft = upload.getvalue() if upload else b""
    if st.button("Generate player predictions", type="primary"):
        try:
            context = MatchContext(day, first or "", second or "", (venue or "").strip(),
                                   toss or "", decision or "")
            activate(provider.load(context, draft, registry))
            if source == "Manual entry":
                st.session_state.candidate_draft = draft.copy()
                st.session_state.draft_generation += 1
            st.rerun()
        except (ValueError, OSError) as error:
            st.error(str(error))


def require_predictions():
    result = st.session_state.get("predictions")
    if result is None:
        st.info("Load the pilot from Overview or enter your contest pool in Match Centre.")
    return result


def points_plot(frame, priority):
    picked = frame.nlargest(12, priority).copy()
    if picked.empty:
        return
    duplicate_names = picked["player_name"].duplicated(keep=False)
    picked["Player"] = picked["player_name"].where(
        ~duplicate_names, picked["player_name"] + " · " + picked["player_id"],
    )
    ordered = picked["Player"].tolist()
    height = max(180, len(picked) * 27)
    series = picked.melt(id_vars=["Player"], value_vars=[
        "conditional_expected_points", "participation_adjusted_expected_points",
    ], var_name="Projection", value_name="Points")
    series["Projection"] = series["Projection"].map({
        "conditional_expected_points": "Conditional",
        "participation_adjusted_expected_points": "Participation-adjusted",
    })
    primary, intervals = st.tabs(["Expected points", "Conditional intervals"])
    with primary:
        chart = alt.Chart(series).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Points:Q", title="Projected fantasy points"),
            y=alt.Y("Player:N", sort=ordered, title=None),
            yOffset="Projection:N",
            color=alt.Color("Projection:N", scale=alt.Scale(domain=["Conditional", "Participation-adjusted"],
                                                             range=[TEAL, LIME]),
                            legend=alt.Legend(orient="bottom", columns=1)),
            tooltip=["Player", "Projection", alt.Tooltip("Points:Q", format=".2f")],
        ).properties(height=height)
        st.altair_chart(chart, width="stretch")
    with intervals:
        chart = alt.Chart(picked).encode(y=alt.Y("Player:N", sort=ordered, title=None))
        bands = chart.mark_rule(color=TEAL, strokeWidth=3).encode(
            x=alt.X("conditional_p10:Q", title="Conditional fantasy points"),
            x2="conditional_p90:Q",
            tooltip=["Player", alt.Tooltip("conditional_p10:Q", title="P10", format=".2f"),
                     alt.Tooltip("conditional_p90:Q", title="P90", format=".2f")],
        )
        median = chart.mark_point(color=LIME, filled=True, size=73).encode(
            x="conditional_median:Q", tooltip=["Player", alt.Tooltip("conditional_median:Q", title="Median", format=".2f")],
        )
        st.altair_chart((bands + median).properties(height=height), width="stretch")
        st.caption("Bars show conditional P10–P90 and dots show the median. Width is constant within each scenario. These intervals do not describe lineup risk.")


def player_predictions():
    st.title("Player Predictions")
    predictions = require_predictions()
    if predictions is None:
        return
    previous.availability_summary(predictions)
    a, b, c = st.columns(3)
    teams = a.multiselect("Franchise", sorted(predictions["team"].unique()))
    roles = b.multiselect("Role", ROLES)
    statuses = c.multiselect("Availability", STATUSES, format_func=AVAILABILITY.get)
    projection = st.radio("Ranking basis", ("Participation-adjusted", "Conditional"), horizontal=True)
    adjusted = projection == "Participation-adjusted"
    priority = "participation_adjusted_expected_points" if adjusted else "conditional_expected_points"
    visible = predictions
    for column, chosen in (("team", teams), ("fantasy_role", roles), ("availability_status", statuses)):
        if chosen:
            visible = visible.loc[visible[column].isin(chosen)]
    visible = visible.sort_values([priority, "player_id"], ascending=[False, True])
    ranked = visible.loc[visible["availability_status"].ne("unavailable")]
    if adjusted:
        ranked = ranked.loc[ranked["activation_probability"].gt(0)]
    ranked = ranked.loc[ranked[priority].notna()]
    if ranked.empty:
        st.info("No ranked players under the current filters. Unknown activation has no adjusted rank.")
    else:
        cards = st.columns(min(3, len(ranked)))
        for position, ((_, player), card) in enumerate(zip(ranked.iterrows(), cards), 1):
            card.metric(f"{position}. {player['player_name']}", f"{player[priority]:.1f} pts")
            card.caption(f"{player['fantasy_role']} · {AVAILABILITY[player['availability_status']]}")
        points_plot(ranked, priority)
    with st.expander("Detailed numerical table"):
        display = visible[list(POINT_FIELDS)].copy()
        display["availability_status"] = display["availability_status"].map(AVAILABILITY)
        st.dataframe(display.rename(columns=POINT_FIELDS), hide_index=True, width="stretch",
                     column_config={POINT_FIELDS[name]: config for name, config in previous.POINT_CONFIG.items()})
    st.download_button("Export filtered predictions", export_csv(visible[list(POINT_FIELDS)]),
                       "crickpredict_predictions_v2.csv", "text/csv")


def contest_form(predictions):
    current = st.session_state.get("contest_rules", illustrative_rules())
    names = predictions.set_index("player_id")["player_name"].to_dict()
    with st.form("contest_v2"):
        cols = st.columns(3)
        size = cols[0].number_input("Lineup size", min_value=2, max_value=MAX_CANDIDATES, value=current.lineup_size)
        budget = cols[1].number_input("Credit budget", min_value=0.01, step=0.5, value=float(current.credit_budget))
        projection = cols[2].selectbox("Projection basis", ("Participation-adjusted", "Conditional"),
                                      index=int(st.session_state.get("contest_mode") == "conditional"))
        with st.expander("Advanced contest constraints"):
            caps = st.columns(3)
            franchise = caps[0].number_input("Franchise cap", min_value=1, max_value=MAX_CANDIDATES,
                                             value=current.max_per_franchise)
            captain = caps[1].number_input("Captain multiplier", min_value=0.0, step=0.25,
                                           value=float(current.captain_multiplier))
            vice = caps[2].number_input("Vice-captain multiplier", min_value=0.0, step=0.25,
                                        value=float(current.vice_captain_multiplier))
            limits = {}
            for role, cell in zip(ROLES, st.columns(4)):
                low, high = current.role_limits[role]
                limits[role] = (
                    cell.number_input(f"{role} min", min_value=0, max_value=MAX_CANDIDATES, value=low),
                    cell.number_input(f"{role} max", min_value=0, max_value=MAX_CANDIDATES, value=high),
                )
            left, right = st.columns(2)
            mandatory = left.multiselect("Additional mandatory players", sorted(names), format_func=names.get,
                                         default=st.session_state.get("v2_mandatory", []))
            excluded = right.multiselect("Additional excluded players", sorted(names), format_func=names.get,
                                         default=st.session_state.get("v2_excluded", []))
        st.caption("Defaults are illustrative. Check your contest’s official limits.")
        submitted = st.form_submit_button("Optimize XI", type="primary")
    if submitted:
        try:
            rules = ContestRules(version="dashboard_contest_v2", description="User-configured contest settings",
                                 lineup_size=size, credit_budget=budget, max_per_franchise=franchise,
                                 role_limits=limits, captain_multiplier=captain, vice_captain_multiplier=vice)
            pool = predictions.assign(locked=predictions["locked"] | predictions["player_id"].isin(mandatory),
                                      excluded=predictions["excluded"] | predictions["player_id"].isin(excluded))
            mode = "adjusted" if projection == "Participation-adjusted" else "conditional"
            result = optimize_match(pool, rules, mode=mode)
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state.update({
                "contest_rules": rules, "contest_pool": pool, "contest_mode": mode,
                "selected_lineup": result, "v2_mandatory": mandatory, "v2_excluded": excluded,
            })
            st.session_state.pop("alternatives", None)


def cricket_ground(lineup):
    rows = []
    for role in ROLES:
        chips = []
        for player in lineup["players"]:
            if player["fantasy_role"] != role:
                continue
            marker = {"captain": "<b>C</b>", "vice": "<b>VC</b>", "player": ""}[
                "captain" if player["player_id"] == lineup["captain"]
                else "vice" if player["player_id"] == lineup["vice_captain"] else "player"
            ]
            chips.append(f'<span class="cp-player-chip">{escape(player["player_name"])}{marker}</span>')
        rows.append(f'<div class="cp-role-row"><strong>{role}</strong>'
                    f'<div class="cp-player-row">{"".join(chips) or "—"}</div></div>')
    st.html('<section class="cp-field" aria-label="Cricket ground with lineup grouped by role">'
            + "".join(rows) + "</section>")


def builder():
    st.title("Fantasy Team Builder")
    predictions = require_predictions()
    if predictions is None:
        return
    previous.availability_summary(predictions)
    contest_form(predictions)
    result = st.session_state.get("selected_lineup")
    if result is None:
        return
    previous.diagnostics(result)
    if not result["lineups"]:
        return
    lineup = result["lineups"][0]
    cricket_ground(lineup)
    previous.render_lineup(lineup, result["mode"])
    st.caption("Projected points use model means. The player intervals are conditional and cannot be combined into a team interval.")
    if st.button("Compare three lineups"):
        rules = st.session_state.contest_rules
        st.session_state.alternatives = optimize_match(
            st.session_state.contest_pool, rules, mode=result["mode"], count=3,
            minimum_difference=min(2, rules.lineup_size),
        )
    alternatives = st.session_state.get("alternatives")
    if alternatives:
        st.subheader("Alternative comparison")
        st.caption("Each lineup is solved sequentially with minimum roster differences.")
        previous.diagnostics(alternatives)
        st.dataframe(pd.DataFrame([
            {"Lineup": i, "Projected points": row["projected_points"], "Credits": row["credits_used"],
             "Verified": all(row["constraint_verification"].values())}
            for i, row in enumerate(alternatives["lineups"], 1)
        ]), hide_index=True, width="stretch")


def analytics():
    st.title("Model Analytics")
    v2, fantasy, manifest = previous.evaluation_reports()
    final, validation, assumptions = st.tabs(["Final holdout", "Development validation", "Methodology"])
    with final:
        if not (holdout_path() / "evaluation.json").is_file():
            st.info("The frozen evaluation report is not available in this workspace.")
        else:
            report = holdout_report(holdout_path())
            st.subheader("Final holdout · walk-forward")
            kpis = st.columns(3)
            kpis[0].metric("Matches", report["matches"])
            kpis[1].metric("Eligible observations", report["eligible_rows"])
            kpis[2].metric("Calendar-date batches", len(report["date_batches"]))
            scenario = st.selectbox("Final scoring scenario", list(report["scenarios"]), format_func=SCENARIO_LABELS.get)
            result = report["scenarios"][scenario]
            metrics = previous.metric_table({METHOD_LABELS[name]: values for name, values in result["overall"].items()})
            st.dataframe(metrics, hide_index=True, width="stretch", column_config=METRIC_DISPLAY)
            selected = result["overall"]["direct_v2"]
            intervals = result["confidence_intervals"]["metric_ci95"]["direct_v2"]
            st.metric("Conditional P10–P90 coverage", f"{selected['interval_coverage']:.1%}")
            st.caption(f"Mean width {selected['interval_width']:.1f} points · 95% match-bootstrap coverage interval "
                       f"{intervals['interval_coverage'][0]:.1%} to {intervals['interval_coverage'][1]:.1%}")
            rows = []
            for name, bands in result["confidence_intervals"]["metric_ci95"].items():
                if "mae" in bands:
                    rows.append({"Method": METHOD_LABELS[name], "MAE": result["overall"][name]["mae"],
                                 "Low": bands["mae"][0], "High": bands["mae"][1]})
            chart = alt.Chart(pd.DataFrame(rows)).encode(
                y=alt.Y("Method:N", title=None, sort=[row["Method"] for row in rows],
                        axis=alt.Axis(labelOverlap=False)),
            )
            rules = chart.mark_rule(color=TEAL, strokeWidth=3).encode(
                x=alt.X("Low:Q", title=["MAE with 95%", "match-bootstrap interval"],
                        scale=alt.Scale(zero=False)), x2="High:Q",
            )
            dots = chart.mark_point(color=LIME, filled=True, size=80).encode(x="MAE:Q",
                                                                            tooltip=["Method", "MAE", "Low", "High"])
            st.altair_chart((rules + dots).properties(height=155), width="stretch")
            with st.expander("Season and historical experience breakdowns"):
                for title, field in (("By calendar season", "by_season"), ("By prior eligible appearances", "by_experience")):
                    st.markdown(f"**{title}**")
                    st.dataframe(pd.DataFrame([
                        {"Group": name, "Rows": group["rows"], "Matches": group["matches"],
                         **group["metrics"]["direct_v2"]}
                        for name, group in result[field].items()
                    ]), hide_index=True, width="stretch")
            st.caption("Retrospective eligible-pool evaluation. V1 HGB component points cover a partial scoring target.")
    with validation:
        st.subheader("2024 fantasy validation")
        metrics = previous.metric_table({METHOD_LABELS[name]: values
                                         for name, values in fantasy["comparison"]["2024"].items()})
        st.dataframe(metrics, hide_index=True, width="stretch", column_config=METRIC_DISPLAY)
        st.subheader("2023 feature ablation")
        target = st.selectbox("Ablation target", list(v2["targets"]),
                              format_func=lambda name: name.removeprefix("target_").replace("_", " ").title())
        group = v2["targets"][target]
        st.dataframe(previous.metric_table(group["ablation_2023"]), hide_index=True, width="stretch")
        evaluation = group["evaluation_2024"]
        st.subheader("2024 component model comparison")
        st.dataframe(previous.metric_table({
            "Saved V1": evaluation["saved_v1_selected_2023"],
            "Retrained V1": evaluation["retrained_v1"],
            "V2 challenger": evaluation["v2_challenger"],
        }), hide_index=True, width="stretch")
    with assumptions:
        st.subheader("Frozen evaluation protocol")
        frozen = json.loads((holdout_path() / "manifest.json").read_text()) if (holdout_path() / "manifest.json").is_file() else {}
        st.write(frozen.get("temporal_policy", "Original training and development artifacts are used for application inference."))
        if frozen:
            st.write(frozen["eligibility"])
        st.caption("The dashboard uses only development history for interactive projections. The holdout page reads aggregate report artifacts.")
        st.subheader("Global feature-group importance")
        scenario = st.selectbox("Importance scenario", list(manifest["models"]), format_func=SCENARIO_LABELS.get)
        importance = manifest["models"][scenario]["importance_mae_increase"]
        st.bar_chart(pd.DataFrame({"Group": list(importance), "MAE increase": list(importance.values())}),
                     x="Group", y="MAE increase", color=TEAL)
        st.caption("Permutation results summarize model behavior across the late-2023 calibration block.")
        st.metric("Passed in accepted V1 dashboard verification", 135)
        st.caption("Regression tests measure implementation correctness. MAE, ranking and interval coverage measure forecasting behavior.")


def main():
    st.set_page_config(page_title="CrickPredict · Fantasy Analytics", page_icon=str(ASSETS / "crickpredict_mark_v2.png"),
                       layout="wide")
    st.html(ASSETS / "dashboard_v2.css")
    st.logo(str(ASSETS / "crickpredict_mark_v2.png"))
    st.sidebar.title("CrickPredict")
    current = st.sidebar.radio("Workspace", previous.PAGES, key="active_page", label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.caption("Local workspace · Manual and CSV providers")
    if current in ("Overview", "Match Centre", "Player Predictions", "Fantasy Team Builder"):
        match_header()
    {
        "Overview": overview, "Match Centre": match_centre, "Player Predictions": player_predictions,
        "Fantasy Team Builder": builder, "Alternative Lineups": previous.alternatives,
        "Model Analytics": analytics, "Player Explorer": previous.explorer,
    }[current]()


if __name__ == "__main__":
    main()
