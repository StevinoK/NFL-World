from __future__ import annotations

import os
import sys
import json
from datetime import datetime
from pathlib import Path

import nfl_data_py as nfl
import numpy as np
import pandas as pd
import streamlit as st

from nflsim.engine.defaults import DEFAULT_SIMULATION_OUTPUT_DIR
from nflsim.sim import background_run
from nflsim.features.game_inputs import (actual_roof, available_slot_players, build_real_game, load_runtime,
                                        pregame_player_snapshot, roster_for_team_week, SLOT_LIMITS)
from nflsim.features.lineup_value import dl_assignments, lineup_values, player_value_tables
from nflsim.features.player_value import GROUP_COLUMN, GROUP_LIMITS, ROSTER_GROUP
from nflsim.names import row_display_name
from nflsim.paths import ROOT, digest
from nflsim.sim.synthetic_games import (DEFAULT_SIMULATIONS, build_league_games, _load_inputs, synthetic_game_row,
                                            synthetic_team_options, team_games, team_table)
from nflsim.sim.runtime import RidgeRuntime
from nflsim.bundle import verify_bundle_hash
from nflsim.bundle_labels import all_bundles, bundle_label as readable_bundle_label
from nflsim.features.forecast_weather import apply_forecast, load_forecast
from nflsim.sim.season import latest_bundle
from nflsim.features.weekly_refresh import refresh_weekly_bundle
from nflsim import ui


@st.cache_resource(show_spinner="Validating and loading Ridge model bundle...")
def cached_runtime(artifact_dir: str, bundle_hash: str) -> RidgeRuntime:
    if verify_bundle_hash(Path(artifact_dir)) != bundle_hash:
        raise ValueError("Ridge bundle changed while dashboard was open; restart the app")
    return load_runtime(Path(artifact_dir))


@st.cache_resource(show_spinner="Checking the bundle's files...")
def verified_hash(artifact_dir: str) -> str:
    return verify_bundle_hash(Path(artifact_dir))


@st.cache_resource(show_spinner="Loading rosters and schedule...", max_entries=2)
def cached_inputs(season: int, artifact_dir: str):
    """Shared between reruns, not copied, so nothing below may change these tables in place."""
    return _load_inputs(season, Path(artifact_dir) / "weekly_inputs")


@st.cache_data(show_spinner="Getting the weather forecast...", ttl=3600)
def cached_forecast(schedule: pd.DataFrame, refreshes: int) -> pd.DataFrame:
    return load_forecast(schedule, refresh=refreshes > 0)


@st.cache_data(show_spinner=False, ttl=600)
def bundle_choices() -> dict[str, str]:
    current = latest_bundle()
    return {str(info.path.resolve()): readable_bundle_label(info, current) for info in all_bundles()}


@st.cache_resource(show_spinner="Loading Ridge feature tables...", max_entries=2)
def cached_tables(artifact_dir: str, feature_hash: str):
    root = Path(artifact_dir)
    players = pd.read_csv(root / "player_stats_wide.csv", dtype={"player_id": str, "game_id": str})
    teams = pd.read_csv(root / "team_stats_wide.csv", dtype={"team": str, "game_id": str})
    return players, teams


_format_result = background_run.format_result
output_run_directory = background_run.output_run_directory


def _weather_override(game_row, overrides):
    row = game_row.copy()
    game_id = str(row.get("game_id", ""))
    if game_id in overrides:
        row["temp"], row["wind"], row["precipitation"] = overrides[game_id]
    return row


def default_save_folder(mode: str, week: int) -> Path:
    if mode == "League ratings":
        return DEFAULT_SIMULATION_OUTPUT_DIR / f"synthetic_home_week_{int(week):02d}"
    return ROOT / "outputs"


def lineup_controls(runtime, player_stats, roster, depth, team, week, kickoff, use_model_rank, key_prefix):
    candidates = available_slot_players(roster, team, week, depth, kickoff, player_stats,
                                        use_model_rank=use_model_rank)
    assignments = {}
    st.markdown(f"**{team} lineup**")
    for position, limit in SLOT_LIMITS.items():
        rows = candidates[position]
        used = set()
        columns = st.columns(limit)
        for index in range(limit):
            slot = f"{position}{index + 1}"
            options = [row["player_id"] for row in rows if row["player_id"] not in used]
            if not options:
                options = [f"ridge_placeholder_{team}_{week}_{slot}"]
                labels = {options[0]: f"Replacement {slot}"}
            else:
                labels = {row["player_id"]: f"{row['player_name']} ({row['player_id']})" for row in rows if row["player_id"] in options}
            default = next((row["player_id"] for row in rows if row["player_id"] in options), options[0])
            selected = columns[index].selectbox(
                slot, options, index=options.index(default), format_func=lambda value, names=labels: names.get(value, value),
                key=f"{key_prefix}_{team}_{slot}",
            help='Player in this lineup slot. Defaults come from the depth chart.')
            used.add(selected)
            assignments[slot] = {"player_id": selected, "player_name": labels.get(selected, selected), "position": position}
    return assignments


def dl_controls(runtime, roster, depth, team, week, kickoff, key_prefix):
    tables = player_value_tables(runtime)
    default = dl_assignments(roster, depth, team, week, kickoff, tables, roster_for_team_week)
    roster_week = roster_for_team_week(roster, team, week)
    pool = roster_week[roster_week.position.map(ROSTER_GROUP).eq("DL")]
    names = {str(row.player_id): row_display_name(row) for row in pool.itertuples()}
    names.update({item["player_id"]: item["player_name"] for item in default})
    ordered = list(dict.fromkeys([item["player_id"] for item in default] + list(names)))
    selected = st.multiselect(f"{team} DL (up to {GROUP_LIMITS['DL']}, weighted by trailing snap share)", ordered,
                              default=[item["player_id"] for item in default], max_selections=GROUP_LIMITS["DL"],
                              format_func=lambda pid: f"{names.get(pid, pid)} ({pid})", key=f"{key_prefix}_{team}_DL", help="Defensive linemen counted in this team's player value. Leave as is to use the depth chart.")
    return [{"player_id": pid, "player_name": names.get(pid, pid), "position": "DL"} for pid in selected]


def player_value_panel(runtime, team, assignments, dl, season, week, kickoff, game_id, key_prefix):
    """Lineup plus-minus vs the bundle's default lineup, with an optional per-group override."""
    tables = player_value_tables(runtime)
    values, components = lineup_values(tables, assignments, dl, season, week, kickoff)
    bundle = (tables.bundle_values(game_id, team) if game_id else None) or {}
    deltas = {column: values[column] - bundle[column] for column in values if column in bundle}
    table = pd.DataFrame([{"group": group, "lineup_pv": values[column], "default_lineup_pv": bundle.get(column, np.nan),
                           "delta": deltas.get(column, np.nan)} for group, column in GROUP_COLUMN.items()])
    betas = tables.betas(season, week)
    effects = []
    for metric, side in (("epa_rate", "subject"), ("rushing_epa_rate", "subject"), ("def_pass_epa_rate", "defense")):
        subset = betas[betas.metric.eq(metric) & betas.side.eq(side)]
        shift = sum(row.beta * deltas.get(row.term, 0.0) for row in subset.itertuples())
        effects.append(f"{metric} {shift:+.4f}")
    st.dataframe(table.round(4), hide_index=True, width="stretch")
    st.caption("Lineup change vs default shifts folded Ridge strength: " + ", ".join(effects))
    with st.expander("Player components", expanded=False):
        columns = ["group", "rank", "player_id", "pm", "pm_source", "share", "weight", "contribution"]
        st.dataframe(components.reindex(columns=columns).round(4), hide_index=True, width="stretch")
    overrides = {}
    if st.checkbox("Override group player values", key=f"{key_prefix}_{team}_pv_override", help='Type your own player value for each position group instead of computing it from the lineup.'):
        inputs = st.columns(len(GROUP_COLUMN))
        for index, (group, column) in enumerate(GROUP_COLUMN.items()):
            overrides[column] = float(inputs[index].number_input(group, value=float(values[column]), format="%.4f",
                                                                 key=f"{key_prefix}_{team}_{column}", help='Your own player value for this group, replacing the computed value.'))
    return {**values, **overrides}, overrides


def player_stat_editor(runtime, player_stats, assignments_by_team, kickoff, editor_key):
    choices = [(team, slot, item["player_id"], item["player_name"])
               for team, slots in assignments_by_team.items() for slot, item in slots.items()]
    labels = {f"{team} {slot}: {name}": (team, slot, player_id)
              for team, slot, player_id, name in choices}
    selected = st.selectbox("Player inputs to edit", list(labels), key=f"{editor_key}_player", help='Choose a player in the lineup, then change the model inputs for that player in the table below.')
    team, slot, player_id = labels[selected]
    position = slot[:-1]
    baseline = pregame_player_snapshot(runtime, player_stats, player_id, kickoff, position)
    overrides = st.session_state.setdefault("ridge_player_overrides", {})
    identity = f"{editor_key}:{team}:{player_id}"
    locked = overrides.get(identity, {})
    columns = list(runtime.required_player_feature_columns)
    frame = pd.DataFrame([{"stat": column, "value": float(locked.get(column, baseline.iloc[0].get(column, 0.0)))} for column in columns])
    version = st.session_state.setdefault("ridge_editor_version", {}).get(identity, 0)
    edited = st.data_editor(frame, key=f"{editor_key}_{player_id}_{version}", hide_index=True, disabled=["stat"],
                            column_config={"value": st.column_config.NumberColumn("value", format="%.4f")})
    apply_col, reset_col = st.columns(2)
    if apply_col.button("Apply these inputs", key=f"apply_{identity}_{version}", help='Use the edited values in the next simulation run.'):
        updates = {str(name): float(value) for name, value in zip(edited.stat, edited.value)
                   if pd.notna(value) and not np.isclose(float(value), float(baseline.iloc[0].get(name, 0.0)))}
        if updates:
            overrides[identity] = updates
        else:
            overrides.pop(identity, None)
        st.session_state.ridge_editor_version[identity] = version + 1
        st.rerun()
    if reset_col.button("Reset player inputs", key=f"reset_{identity}_{version}", disabled=not bool(locked), help="Discard this player's edits and go back to the model's values."):
        overrides.pop(identity, None)
        st.session_state.ridge_editor_version[identity] = version + 1
        st.rerun()
    return {team: {player_id: locked} } if locked else {}


def apply_pending_bundle(session_state, options=None):
    """Apply a refreshed bundle selection before its selector is instantiated."""
    pending = session_state.pop("ridge_bundle_path_pending", None)
    if pending is not None:
        if options is None or str(pending) in {str(Path(option).resolve()) for option in options}:
            session_state["ridge_bundle_choice"] = str(Path(pending).resolve())
    return pending


def results_panel(summary, player_rows):
    ui.section("Results")
    if len(summary) == 1:
        game = summary.iloc[0]
        tiles = st.columns(5)
        tiles[0].metric(f"{game.away_team} median", f"{game.away_median:.1f}")
        tiles[1].metric(f"{game.home_team} median", f"{game.home_median:.1f}")
        tiles[2].metric(f"{game.home_team} win", f"{game.home_win_probability:.1%}")
        tiles[3].metric("Spread (home - away)", f"{game.spread_median:+.1f}")
        tiles[4].metric("Total", f"{game.total_median:.1f}")
    st.dataframe(
        ui.styled_frame(
            summary,
            {"home_median": ui.number, "away_median": ui.number, "spread_median": ui.signed, "total_median": ui.number, "home_win_probability": ui.percent},
            {"spread_median": (0.0, ui.SPREAD_SCALE), "home_win_probability": (0.5, ui.WIN_SCALE)},
        ),
        hide_index=True, width="stretch", column_config={
            "game_id": "Game", "week": "Week", "home_team": "Home", "away_team": "Away", "simulations": "Sims", "home_median": "Home pts",
            "away_median": "Away pts", "spread_median": "Spread (home)", "total_median": "Total", "home_win_probability": "Home win",
        },
    )
    fantasy_table(player_rows)


def ratings_panel(table, player_rows):
    """League ratings: one row per rated team (``team_table``), every opponent at a neutral site."""
    ui.section("Results")
    st.dataframe(
        ui.styled_frame(
            table,
            {"points_for": ui.number, "points_against": ui.number, "margin_mean": ui.signed, "margin_median": ui.signed,
             "total_median": ui.number, "win_probability": ui.percent},
            {"margin_mean": (0.0, ui.SPREAD_SCALE), "win_probability": (0.5, ui.WIN_SCALE)},
        ),
        hide_index=True, width="stretch", column_config={
            "team": "Team", "simulations": "Sims", "points_for": "Pts for", "points_against": "Pts against",
            "margin_mean": "Margin (mean)", "margin_median": "Margin (median)", "total_median": "Total", "win_probability": "Win",
        },
    )
    fantasy_table(player_rows)


def fantasy_table(player_rows):
    number = st.column_config.NumberColumn
    fantasy = (player_rows.groupby(["team", "position", "player_name"], as_index=False).fantasy_points.mean()
               .sort_values("fantasy_points", ascending=False))
    st.dataframe(fantasy, hide_index=True, width="stretch", column_config={
        "team": "Team", "position": "Pos", "player_name": "Player",
        "fantasy_points": number("Fantasy pts (mean)", format="%.1f"),
    })


def main():
    ui.page("Ridge PV Game Simulator")
    header_slot = st.container()
    model_box, slate_box, run_box, output_box, ops_box = (st.sidebar.container() for _ in range(5))
    ui.section("Model", model_box)
    ui.section("Slate", slate_box)
    ui.section("Simulation", run_box)
    ui.section("Output", output_box)
    ui.section("Data operations", ops_box)
    choices = bundle_choices()
    bundle_options = list(choices)
    apply_pending_bundle(st.session_state, bundle_options)
    current_choice = st.session_state.get("ridge_bundle_choice")
    if current_choice not in bundle_options:
        current_choice = bundle_options[0]
    artifact_text = model_box.selectbox(
        "Ridge bundle", bundle_options, index=bundle_options.index(current_choice),
        format_func=choices.get, key="ridge_bundle_choice",
    help="Which version of the models to use. Each is named for what changed. 'Current' is the newest one that can simulate upcoming games; 'training data only' bundles cannot.")
    artifact_dir = Path(artifact_text).expanduser().resolve()
    if not artifact_dir.is_dir():
        st.error(f"Ridge bundle directory not found: {artifact_dir}")
        st.stop()
    bundle_hash = verified_hash(str(artifact_dir))
    runtime = cached_runtime(str(artifact_dir), bundle_hash)
    with ops_box.expander("Weekly data refresh", expanded=False):
        refresh_season = datetime.now().year
        st.caption(f"Active data season: {refresh_season}. Historical seasons are kept frozen.")
        st.caption("Downloads the active season, preserves earlier frozen PBP/roster history, builds scheduled pregame rows, and publishes a new immutable Ridge bundle. Model weights and the validated 2024 ridge selection are reused.")
        if st.button("Refresh data and Ridge features", key="ridge_refresh_button", help='Download the latest games and rosters, and publish a new bundle for upcoming games. Takes several minutes. The models themselves are not retrained.'):
            try:
                with st.status(f"Refreshing {refresh_season} data and features... this can take several minutes.", expanded=True):
                    # DL plus-minus needs participation data, published only after the season: carry 2025's.
                    new_bundle = refresh_weekly_bundle(refresh_season, artifact_dir, allow_stale_pm_groups=("DL",))
                st.session_state["ridge_bundle_path_pending"] = str(new_bundle)
                st.cache_resource.clear()
                st.cache_data.clear()
                st.success(f"Published Ridge bundle {new_bundle.name}; reloading dashboard.")
                st.rerun()
            except Exception as error:
                st.error(f"Weekly Ridge refresh failed. Existing bundle remains unchanged. {error}")
    if artifact_dir.parent.name == "bundles":
        with ops_box.expander("Modal bundle upload", expanded=False):
            st.caption("Upload only publishes this immutable bundle to the isolated Ridge Modal volume. It does not deploy code or start simulations.")
            confirm_upload = st.checkbox("I authorize upload to the Ridge Modal volume", key="ridge_confirm_upload", help='Required before uploading. This copies the bundle to your Modal cloud storage.')
            if st.button("Upload selected Ridge bundle", disabled=not confirm_upload, key="ridge_upload_button", help='Copy this bundle to Modal so cloud runs can use it. Starts no simulations.'):
                try:
                    from nflsim.remote.sync_artifacts import upload_bundle
                    uploaded_hash = upload_bundle(artifact_dir, confirmed=confirm_upload)
                    st.success(f"Uploaded Ridge bundle {uploaded_hash} to the isolated Modal volume.")
                except Exception as error:
                    st.error(f"Ridge Modal upload failed: {error}")
    players, teams = cached_tables(str(artifact_dir), digest(artifact_dir / "feature_manifest.json"))
    available_seasons = sorted({int(value[:4]) for value in teams.game_id.astype(str) if value[:4].isdigit()})
    if not available_seasons:
        st.error("No season-tagged Ridge team rows are available.")
        st.stop()
    default_season = available_seasons[-1]
    season = slate_box.selectbox("Season", available_seasons, index=len(available_seasons)-1,
                                 help="Seasons with generated Ridge feature rows.")
    schedule, roster, depth = cached_inputs(int(season), str(artifact_dir))
    # League ratings stay free of this week's forecast, so they compare fairly from week to week.
    synthetic_schedule = schedule.copy()
    with ops_box.expander("Weather forecast", expanded=False):
        st.caption("Upcoming outdoor games use Open-Meteo's forecast for kickoff, saved once a day. Domes and retractable roofs get none.")
        if st.button("Get the latest forecast", key="weather_refresh", help="Replace today's saved forecast with the newest one."):
            st.session_state["weather_refreshes"] = st.session_state.get("weather_refreshes", 0) + 1
    forecast = cached_forecast(schedule, st.session_state.get("weather_refreshes", 0))
    schedule = apply_forecast(schedule, forecast)
    if schedule.empty:
        st.error(f"No regular-season schedule for {season}.")
        st.stop()
    ready_ids = set(teams.game_id.astype(str))
    schedule = schedule[schedule.game_id.astype(str).isin(ready_ids)].copy()
    team_counts = teams[teams.game_id.astype(str).isin(schedule.game_id.astype(str))].groupby("game_id").team.nunique()
    schedule = schedule[schedule.game_id.astype(str).map(team_counts).fillna(0).eq(2)]
    if schedule.empty:
        st.warning("No scheduled games have Ridge pregame feature rows for both teams. Build future-week Ridge features before forecasting unplayed games.")
        st.stop()
    weeks = sorted(schedule.week.astype(int).unique())
    # Open on the coming week: the first with an unplayed game.
    unplayed = schedule[pd.to_numeric(schedule.get("home_score"), errors="coerce").isna()] if "home_score" in schedule else schedule.iloc[:0]
    upcoming = int(unplayed.week.astype(int).min()) if not unplayed.empty else weeks[-1]
    week = slate_box.selectbox("Week", weeks, index=weeks.index(upcoming) if upcoming in weeks else 0, help='Week to simulate. Opens on the next week with unplayed games.')
    week_rows = schedule[schedule.week.astype(int).eq(int(week))].sort_values(["gameday", "game_id"])
    game_labels = {f"{row.away_team} @ {row.home_team} ({pd.Timestamp(row.gameday).date()})": row.game_id for row in week_rows.itertuples()}
    selected_label = slate_box.selectbox("Game", list(game_labels), help='The game to simulate when Run type is Single game.')
    selected_id = game_labels[selected_label]
    mode = slate_box.radio("Run type", ["Single game", "Full week", "League ratings"], help='Single game: one matchup. Full week: every game this week. League ratings: each team against the whole league, itself included, for power rankings.')
    with header_slot:
        ui.header("Game Simulator", "Ridge player-value models: simulate a game, a full week or ratings against the whole league.",
                  {"Bundle": choices[str(artifact_dir)].split(" · ")[0], "Season": season,
                   "Week": week, "Mode": mode}, eyebrow="Ridge PV")
        st.caption("Note: the QB team-start count keeps its trained feature contract; its training rows matched players "
                   "on same-game pass attempts. A pregame-only refit is a planned validation item.")
    ui.section("Game setup")
    weather_overrides = {}
    outdoor_rows = []
    for _, row in week_rows.iterrows():
        if actual_roof(row) == "outdoors":
            outdoor_rows.append({"game_id": str(row.game_id), "away_team": row.away_team, "home_team": row.home_team,
                                 "temp": pd.to_numeric(pd.Series([row.get("temp")]), errors="coerce").iloc[0],
                                 "wind": pd.to_numeric(pd.Series([row.get("wind")]), errors="coerce").iloc[0],
                                 "precipitation": pd.to_numeric(pd.Series([row.get("precipitation")]), errors="coerce").iloc[0],
                                 "source": "Forecast" if pd.notna(row.get("temp")) else "None"})
    if outdoor_rows:
        with st.expander("Outdoor game weather", expanded=False):
            edited_weather = st.data_editor(
                pd.DataFrame(outdoor_rows), hide_index=True, width="stretch",
                disabled=["game_id", "away_team", "home_team", "source"],
                column_config={
                    "temp": st.column_config.NumberColumn("Temperature (F)", format="%.0f", help="Kickoff temperature. Edit to test other weather."),
                    "wind": st.column_config.NumberColumn("Wind (mph)", format="%.0f", help="Kickoff wind speed. Edit to test other weather."),
                    "precipitation": st.column_config.NumberColumn("Precipitation (mm)", format="%.1f", help="Rain and melted snow forecast during the game. Edit to test other weather."),
                    "source": st.column_config.TextColumn("Source", help="Forecast: Open-Meteo, including its archive for past games. None: too far ahead, or before 2018, so the model treats the weather as unknown."),
                },
                key=f"weather_{season}_{week}",
            )
            weather_overrides = {
                str(row.game_id): (float(row.temp), float(row.wind), float(row.precipitation))
                for row in edited_weather.itertuples()
                if pd.notna(row.temp) and pd.notna(row.wind) and pd.notna(row.precipitation)
            }
    simulations = int(run_box.number_input("Simulations per pairing" if mode == "League ratings" else "Simulations per game", min_value=1, max_value=10000, value=DEFAULT_SIMULATIONS if mode == "League ratings" else 20, step=5, help='More simulations give steadier results and take proportionally longer. 20 is a quick look; about 2,000 suits a final weekly run.'))
    backend = run_box.selectbox("Backend", ["Local", "Modal"], help='Local runs on this PC. Modal runs in the cloud, which is much faster for big runs but needs the bundle uploaded first.')
    parallelism = int(run_box.number_input("Workers / containers", min_value=1, value=1 if backend == "Local" else 8, step=1, help="Simulations running at once: CPU workers for Local, cloud containers for Modal. More is faster, up to your PC's limit."))
    use_model_rank = run_box.checkbox("Rank slots using model metrics", value=True, help='Order players within a position by model metrics. Turn off to use the depth chart order.')
    if mode == "League ratings":
        team_options = synthetic_team_options(synthetic_schedule)
        selected_teams = st.multiselect("Teams", team_options, default=team_options, help='Teams to rate. Each plays the whole league at a neutral site in mild weather, and the weather table does not apply.')
    else:
        selected_teams = []
    customize_lineup = st.checkbox("Customize depth chart and player inputs", value=mode == "Single game",
                                   disabled=mode == "Full week", help="Change who starts, and edit a player's model inputs, for this run only.")
    custom_assignments = {}
    custom_player_overrides = {}
    custom_dl, custom_pv, lineup_pv = {}, {}, {}
    if customize_lineup and mode in {"Single game", "League ratings"}:
        if mode == "Single game":
            customize_teams = [str(week_rows.loc[week_rows.game_id.astype(str).eq(str(selected_id)), "home_team"].iloc[0]),
                               str(week_rows.loc[week_rows.game_id.astype(str).eq(str(selected_id)), "away_team"].iloc[0])]
            custom_game_row = week_rows.loc[week_rows.game_id.astype(str).eq(str(selected_id))].iloc[0]
        else:
            if not selected_teams:
                customize_teams = []
            else:
                customize_team = st.selectbox("Customize this team", selected_teams, help='The team whose lineup you want to change in this run, in all of its games.')
                customize_teams = [customize_team]
            custom_game_row = (synthetic_game_row(synthetic_schedule, customize_teams[0], int(week))
                               if customize_teams else week_rows.iloc[0])
        kickoff = pd.Timestamp(custom_game_row.gameday)
        custom_key = f"{season}_{week}_{selected_id if mode == 'Single game' else 'league'}"
        for team in customize_teams:
            with st.expander(f"{team} depth chart", expanded=False):
                custom_assignments[team] = lineup_controls(
                    runtime, players, roster, depth, team, int(week), kickoff,
                    use_model_rank, custom_key,
                )
                if player_value_tables(runtime) is not None:
                    custom_dl[team] = dl_controls(runtime, roster, depth, team, int(week), kickoff, custom_key)
                    lineup_pv[team], overrides = player_value_panel(
                        runtime, team, custom_assignments[team], custom_dl[team], int(season), int(week), kickoff,
                        str(selected_id) if mode == "Single game" else None, custom_key)
                    if overrides:
                        custom_pv[team] = overrides
        if custom_assignments:
            with st.expander("Edit one player's Ridge model inputs", expanded=False):
                selected_override = player_stat_editor(runtime, players, custom_assignments, kickoff, custom_key)
                custom_player_overrides = selected_override
    run_id = output_box.text_input("Run ID", f"ridge-{season}-w{int(week):02d}-{datetime.now():%Y%m%d-%H%M%S}", key="ridge_run_id", help="Name of this run's output folder. The default includes the date and time.")
    save_key = f"ridge_synthetic_save_folder_{int(week):02d}" if mode == "League ratings" else "ridge_save_folder"
    save_folder = output_box.text_input("Save folder", str(default_save_folder(mode, int(week))), key=save_key, help="Where this run's results are saved. Results pages only list runs saved under nflsim/outputs.")

    ui.section("Run")
    if st.button("Run Ridge simulations", type="primary", help='Start the run with the settings on this page. It runs on this PC in the background, so you can leave the page and come back for the results.'):
        if backend == "Modal":
            upload_record = ROOT / "config/last_upload.json"
            if not upload_record.exists() or json.loads(upload_record.read_text()).get("bundle_hash") != bundle_hash:
                st.error("This Ridge bundle is not uploaded to the isolated Modal volume. Use the confirmation-gated upload control first.")
                st.stop()
        if mode == "Single game":
            rows = week_rows[week_rows.game_id.astype(str).eq(str(selected_id))]
        else:
            rows = week_rows
        prepared = []
        failures = []
        with st.status("Preparing Ridge game inputs..."):
            if mode == "League ratings":
                custom = {team: {"assignments": custom_assignments.get(team), "player_overrides": custom_player_overrides.get(team, {}),
                                 "dl": custom_dl.get(team), "pv_override": custom_pv.get(team)} for team in custom_assignments}
                prepared, missing = build_league_games(runtime, players, teams, roster, depth, synthetic_schedule, int(week), simulations,
                                                       selected_teams, use_model_rank, custom)
                failures.extend(f"{item['team']}: {item['error']}" for item in missing)
            else:
                for _, row in rows.iterrows():
                    try:
                        row = _weather_override(row, weather_overrides)
                        prepared.append(build_real_game(runtime, players, teams, roster, depth,
                                                        schedule, row, simulations, use_model_rank,
                                                        assignments_by_team=custom_assignments,
                                                        player_overrides=custom_player_overrides,
                                                        dl_by_team=custom_dl or None, pv_overrides=custom_pv or None))
                    except (ValueError, KeyError) as error:
                        failures.append(f"{row.game_id}: {error}")
        if failures:
            st.warning("Skipped games:\n" + "\n".join(failures))
        if not prepared:
            st.error("No valid Ridge games were prepared; no Bayesian fallback was attempted.")
            st.stop()
        manifest = {
            "run_id": run_id, "season": int(season), "week": int(week),
            "mode": mode, "backend": backend, "simulations_per_game": simulations,
            "bundle_hash": bundle_hash, "feature_manifest_sha256": digest(artifact_dir / "feature_manifest.json"),
            "fantasy_scoring": "game_sim_fantasy.add_fantasy_points",
            "weather_forecast": {"source": "Open-Meteo", "fetched_on": sorted(set(forecast.fetched_on.astype(str))), "games": len(forecast)},
            "player_value": {"custom_lineup_pv": lineup_pv, "pv_overrides": custom_pv,
                             "custom_dl": {team: [item["player_id"] for item in items] for team, items in custom_dl.items()}},
            "league_home_away_swap": (
                "roles reversed halfway through each pairing; a team against itself gets half the simulations"
                if mode == "League ratings" else "not applicable"
            ),
        }
        try:
            job = background_run.start_job(prepared, artifact_dir=artifact_dir, bundle_hash=bundle_hash, backend=backend,
                                           parallelism=parallelism, run_id=run_id, save_folder=save_folder, mode=mode,
                                           manifest=manifest)
        except (ValueError, OSError, FileExistsError) as error:
            st.error(f"Cannot start the run: {error}")
            st.stop()
        st.session_state["ridge_job"] = str(job)

    job_panel()


def job_label(job: Path) -> str:
    info, state = background_run.job_info(job), background_run.status(job)
    when = str(info.get("created", ""))[5:16].replace("T", " ")
    return f"{info.get('run_id', job.name)} · {state.get('state', '?')} · {when}"


@st.fragment(run_every=2)
def job_progress(job: str) -> None:
    """Live progress while a run is going; redraws the page once when it ends."""
    state = background_run.status(Path(job))
    if state.get("state") != background_run.RUNNING:
        st.rerun()
    total = int(state.get("total") or background_run.job_info(Path(job)).get("simulations") or 0)
    done = int(state.get("done") or 0)
    st.progress(min(done / total, 1.0) if total else 0.0, text=f"Ridge simulations {done:,}/{total:,}")
    if st.button("Cancel run", key=f"cancel_{Path(job).name}", help="Stops this run and its workers. Nothing is saved."):
        background_run.cancel(Path(job))
        st.rerun()


def job_panel() -> None:
    """The newest simulator run (or one picked from recent runs): progress while it runs, results when it's done.
    Runs live in their own process, so this works after leaving the page or reopening it on another device."""
    jobs = background_run.recent_jobs()
    if not jobs:
        return
    by_name = {str(job): job for job in jobs}
    started_here = st.session_state.get("ridge_job")
    default = started_here if started_here in by_name else str(jobs[0])
    chosen = st.selectbox("Simulator run", list(by_name), index=list(by_name).index(default), format_func=lambda key: job_label(by_name[key]),
                          key="ridge_job_pick", help="Runs keep going if you leave this page. The newest is shown first.")
    job = by_name[chosen]
    info, state = background_run.job_info(job), background_run.status(job)
    if state.get("state") == background_run.RUNNING:
        st.caption("Running on this PC. You can leave this page or lock your phone; come back for the results.")
        job_progress(str(job))
    elif state.get("state") == background_run.DONE:
        destination = Path(state["destination"])
        try:
            games, player_rows, summary = background_run.load_results(destination)
        except OSError as error:
            st.warning(f"The run finished but its output folder can't be read: {error}")
            return
        st.success(f"Wrote Ridge simulation outputs to {destination}")
        if info.get("mode") == "League ratings":
            table = team_table(games)
            ratings_panel(table, player_rows[player_rows.team.isin(table.team)])
        else:
            results_panel(summary, player_rows)
    elif state.get("state") == background_run.CANCELLED:
        st.info("This run was cancelled; nothing was saved.")
    else:
        st.error(f"This run failed: {state.get('error', 'unknown error')}")
        if state.get("traceback"):
            with st.expander("Details"):
                st.code(state["traceback"])


if __name__ == "__main__":
    if not st.runtime.exists():
        os.execv(sys.executable, [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())])
    main()
