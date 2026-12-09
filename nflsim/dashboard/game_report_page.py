"""Game report: per-player EPA by outcome for played games, with win-probability and EPA worms and a drive filter.

Reads nflverse play-by-play (and season rosters for positions). Logic lives in game_report.py and game_flow.py.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import nfl_data_py as nfl
import pandas as pd
import streamlit as st

from nflsim import schedules, ui
from nflsim.dashboard import game_flow, game_report, weekly_copy

LEFT_COLOR = "#636EFA"
RIGHT_COLOR = "#EF553B"
# team_stats_wide uses LA/LV; nflverse team_desc historically carries both spellings.
TEAM_DESC_ALIASES = {"LA": "LAR", "LAR": "LA", "LV": "OAK", "OAK": "LV"}


def current_nfl_season(today: Optional[pd.Timestamp] = None) -> int:
    today = today or pd.Timestamp.today()
    return today.year if today.month >= 9 else today.year - 1


REPORT_PBP_COLUMNS = sorted(set(game_report.PBP_COLUMNS) | set(game_flow.GAME_COLUMNS))


@st.cache_data(show_spinner="Loading play-by-play...", ttl=3600)
def load_pbp(season: int) -> pd.DataFrame:
    return nfl.import_pbp_data([season], columns=REPORT_PBP_COLUMNS, downcast=True, cache=False)


@st.cache_data(show_spinner=False, ttl=3600)
def load_player_segments(season: int) -> pd.DataFrame:
    pbp, roster = load_pbp(season), load_roster(season)
    segments = game_report.attach_roster(game_report.build_player_segments(pbp), roster)
    return game_report.attach_starting_qbs(segments, game_report.starting_qbs(pbp, roster))


@st.cache_data(show_spinner=False, ttl=3600)
def load_roster(season: int) -> pd.DataFrame:
    """Season roster (player_id, position, team, jersey_number); empty if unavailable."""
    try:
        roster = nfl.import_seasonal_rosters([season])
    except Exception:
        return pd.DataFrame(columns=["player_id", "position", "team", "jersey_number"])
    keep = [c for c in ("player_id", "position", "team", "jersey_number") if c in roster.columns]
    return roster[keep]


@st.cache_data(show_spinner=False)
def _team_color_tables() -> Tuple[Dict[str, str], Dict[str, str]]:
    try:
        desc = nfl.import_team_desc()[["team_abbr", "team_color", "team_color2"]]
    except Exception:
        return {}, {}
    primary = dict(zip(desc["team_abbr"], desc["team_color"]))
    secondary = dict(zip(desc["team_abbr"], desc["team_color2"]))
    for alias, source in TEAM_DESC_ALIASES.items():
        primary.setdefault(alias, primary.get(source))
        secondary.setdefault(alias, secondary.get(source))
    return primary, secondary


def matchup_colors(home: str, away: str) -> Dict[str, str]:
    primary, secondary = _team_color_tables()
    return game_flow.distinct_team_colors(home, away, primary, secondary, RIGHT_COLOR, LEFT_COLOR)


def render_drive_filter(
    selected: pd.DataFrame,
    game_id: str,
    drives: pd.DataFrame,
    chart_event: Optional[object] = None,
    filtered: bool = False,
) -> pd.DataFrame:
    """Drive picker for the player chart; clicking/box-selecting drive bars also sets it.
    ``drives`` are the ones the drive chart shows; when ``filtered``, an empty picker means
    just those drives rather than the whole game."""
    chart_drives = drives
    drives = drives[drives["team"].isin(selected["team"].unique())]
    if drives.empty:
        return selected.iloc[0:0] if filtered else selected
    options = drives["drive"].tolist()
    labels = dict(zip(drives["drive"], drives["label"]))
    key = f"report_drives_{game_id}"
    sig_key = f"{key}_chart_selection"

    if chart_event is not None:
        points = chart_event.get("selection", {}).get("points", []) if hasattr(chart_event, "get") else []
        picked = game_flow.drive_at_x(chart_drives, [p["x"] for p in points if "x" in p])
        from_chart = [d for d in picked if d in options]
        # Only a new chart selection overrides the picker, so manual edits stick.
        if st.session_state.get(sig_key) != tuple(from_chart):
            st.session_state[sig_key] = tuple(from_chart)
            st.session_state[key] = from_chart
    if key in st.session_state:
        st.session_state[key] = [d for d in st.session_state[key] if d in options]
    chosen = st.multiselect(
        "Drives", options, format_func=labels.get, key=key,
        placeholder="All shown drives" if filtered else "All drives",
        help="Filters the player EPA chart; leave empty for all drives in the drive chart. Click or "
             "box-select bars in the drive chart (double-click to clear), or pick here.",
    )
    if not chosen:
        return game_report.select_drives(selected, game_id, options) if filtered else selected
    return game_report.select_drives(selected, game_id, chosen)


def render_drive_table(drives: pd.DataFrame) -> None:
    table = game_flow.drive_table(drives)
    signed = lambda value: "" if pd.isna(value) else f"{value:+.2f}"
    st.dataframe(
        ui.styled_frame(
            table,
            {"EPA": signed, "EPA/play": signed, "Play EPA": signed, "Success": ui.percent},
            {"EPA": (0.0, 4.0), "EPA/play": (0.0, 0.5), "Play EPA": (0.0, 3.0)},
        ),
        use_container_width=True,
        height=35 * (len(table) + 1) + 3,
        column_config={
            "Drive": st.column_config.NumberColumn("#", width=40),
            "Team": st.column_config.TextColumn(width=55),
            "Start": st.column_config.TextColumn(width=75, help="Quarter and game clock when the drive began."),
            "From": st.column_config.TextColumn(width=70, help="Starting field position."),
            "Plays": st.column_config.NumberColumn(width=50),
            "Yards": st.column_config.NumberColumn(width=55),
            "1st downs": st.column_config.NumberColumn(width=70),
            "Time": st.column_config.TextColumn(width=55, help="Time of possession."),
            "Result": st.column_config.TextColumn(width=75),
            "Success": st.column_config.TextColumn(width=70, help="Share of plays nflverse counts as successful."),
            "Biggest play": st.column_config.TextColumn(width="large", help="The drive's play with the largest EPA swing, either way."),
            "Play EPA": st.column_config.TextColumn(width=75, help="EPA of the biggest play."),
        },
    )


def render_player_charts(selected: pd.DataFrame, group_by: str, box_layout: str, sort_by: str, shade_qb: bool) -> None:
    """QBs and everyone else in separate charts, so passing EPA doesn't set the scale for the receivers and backs."""
    others = [p for p in game_report.POSITION_GROUPS if p != "QB"]
    groups = [("QB", "Quarterbacks", game_report.filter_positions(selected, group_by, ["QB"])),
              ("players", "Other players", game_report.filter_positions(selected, group_by, others))]
    for key, name, part in groups:
        if part.empty:
            continue
        bars = len(game_report.category_table(part, group_by, sort_by))
        fig = game_report.build_epa_figure(part, group_by, title=f"{name}: EPA by outcome", layout=box_layout,
                                           sort_by=sort_by, shade_by_qb=shade_qb, height=520 if key == "QB" else 620)
        # Streamlit's chart theme drops plotly fill patterns, which hides the touchdown boxes.
        # On phones, keep about 40 px per bar (room for the two-line player labels) and let the chart scroll sideways.
        ui.phone_scroll(f"report_player_chart_{key}", 40 * bars + 110).plotly_chart(fig, use_container_width=True, theme=None)
        ui.image_actions(fig, f"{name.lower()} EPA by outcome", width=max(ui.ARTICLE_WIDTH, 40 * bars + 110))


def render_single_game(pbp: pd.DataFrame, segments: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Win-probability and EPA worms plus drive summary; returns the game's player segments."""
    catalog = game_flow.game_catalog(pbp)
    if catalog.empty:
        st.info("No completed games found for the selected seasons.")
        return None
    labels = dict(zip(catalog["label"], catalog["game_id"]))
    game_label = st.selectbox("Game", list(labels), key="report_single_game")
    game_id = labels[game_label]
    game_name = game_label.replace("·", "").replace("@", "at")
    plays = game_flow.game_plays(pbp, game_id)
    home, away = plays["home_team"].iloc[0], plays["away_team"].iloc[0]
    colors = matchup_colors(home, away)

    include_st = st.checkbox(
        "Include special teams in EPA", value=False, key="report_include_st",
        help="Adds kickoffs, punts, field goals and extra points to the EPA worm, drive EPA and biggest plays.",
    )
    left, right = st.columns(2)
    wp_fig = game_flow.build_wp_figure(plays, colors[home], colors[away])
    left.plotly_chart(wp_fig, use_container_width=True, theme=None)
    ui.image_actions(wp_fig, f"{game_name} win probability", container=left)
    worm_fig = game_flow.build_epa_worm(plays, colors, include_special_teams=include_st)
    right.plotly_chart(worm_fig, use_container_width=True, theme=None)
    ui.image_actions(worm_fig, f"{game_name} cumulative EPA", container=right)

    all_drives = game_flow.drive_summary(plays, include_special_teams=include_st)
    halves = [h for h in game_flow.HALVES if h in set(game_flow.drive_half(all_drives["qtr"]))] if len(all_drives) else []
    pick = st.columns(3)
    teams = pick[0].multiselect("Offense", [away, home], key=f"report_drive_teams_{game_id}", placeholder="Both teams")
    half = pick[1].multiselect("Half", halves, key=f"report_drive_halves_{game_id}", placeholder="Whole game")
    outcomes = pick[2].multiselect("Outcome", game_flow.drive_outcomes(all_drives),
                                   key=f"report_drive_outcomes_{game_id}", placeholder="Any result")
    drives = game_flow.filter_drives(all_drives, teams, half, outcomes)
    filtered = len(drives) < len(all_drives)
    if drives.empty:
        st.info("No drives match these filters.")
        event = None
    else:
        segs = game_flow.drive_segments(plays, all_drives, include_st)
        drive_fig = game_flow.build_drive_figure(drives, colors, segs)
        # On phones, about 44 px per drive (room for the team and result under each bar), scrolling sideways.
        # The key changes with the filters so a selection never points at a different drive set.
        chart_key = f"report_drive_chart_{game_id}_" + "|".join(["+".join(teams), "+".join(half), "+".join(outcomes)])
        event = ui.phone_scroll("report_drive_chart", 44 * len(drives) + 110).plotly_chart(
            drive_fig, use_container_width=True, theme=None,
            on_select="rerun", selection_mode=("points", "box"), key=chart_key,
        )
        # Wide enough that each drive keeps its team and result label.
        ui.image_actions(drive_fig, f"{game_name} EPA per drive", width=max(ui.ARTICLE_WIDTH, 44 * len(drives) + 110))
    with st.expander("Drive table", expanded=False):
        render_drive_table(drives)

    st.subheader("Player EPA")
    selected = segments[segments["game_id"] == game_id]
    return render_drive_filter(selected, game_id, drives, event, filtered=filtered)


@st.cache_data(show_spinner=False, ttl=3600)
def load_schedule(season: int) -> pd.DataFrame:
    return schedules.import_schedules([season])


def default_copy_week(schedule: pd.DataFrame) -> int:
    """The latest week with a final score, or the first week when none is played yet."""
    played = schedule.dropna(subset=["home_score", "away_score"]) if {"home_score", "away_score"} <= set(schedule.columns) else schedule.iloc[0:0]
    return int(played["week"].max()) if len(played) else int(schedule["week"].min())


def render_weekly_copy(latest: int) -> None:
    """Season and week pickers with a download button for that week's Word file to write under."""
    columns = st.columns([2, 2, 3], vertical_alignment="bottom")
    season = columns[0].selectbox("Weekly copy season", list(range(latest, 1998, -1)), key="report_copy_season")
    try:
        schedule = load_schedule(int(season))
    except Exception as error:
        columns[2].warning(f"Could not load the {season} schedule: {error}")
        return
    weeks = sorted(schedule["week"].dropna().astype(int).unique())
    if not weeks:
        return
    week = columns[1].selectbox(
        "Week", weeks, index=weeks.index(default_copy_week(schedule)), key=f"report_copy_week_{season}",
        format_func=lambda number: f"Week {number}",
    )
    games = schedule[schedule["week"] == week]
    columns[2].download_button(
        "Weekly copy (.docx)",
        weekly_copy.build_docx(weekly_copy.game_rows(games), f"Week {week} game report", f"{season} season, {len(games)} games"),
        file_name=f"{season}-week{week}-copy.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        key="report_weekly_copy",
        help="A Word file with one section per game that week: Game, Time, Closing Line and Imp Win % "
             "(from the moneylines, margin removed), the final score once played, and blank space to write under.",
    )


def main() -> None:
    ui.page("Game Report")
    ui.header("Game report", "Player EPA by outcome for games already played, from nflverse play-by-play.", eyebrow="Game results")
    st.caption(
        "Each box is one target, pass, carry, scramble, sack or untargeted pass (completions split into air and YAC); bars are "
        "grouped by position (QB, RB, WR, TE). In the packed layout a box's area is its EPA. Boxes above the line added EPA, boxes below cost EPA, and outcome "
        "colors keep the same order away from the line in every bar. Hatched boxes are touchdowns "
        "(/ = offense scored, x = defensive return TD). The diamond is the player's net EPA. Targeted passes "
        "count for both the QB (Passes) and the receiver, so bars don't add up to team EPA unless one of "
        "Passes or Targets is excluded."
    )
    latest = current_nfl_season()
    render_weekly_copy(latest)
    controls = st.columns([2, 2, 2])
    seasons = controls[0].multiselect(
        "Seasons", list(range(latest, 1998, -1)), default=[latest], key="report_seasons"
    )
    mode = controls[1].radio(
        "Select by", ["Single game", "Team games", "Players"], horizontal=True, key="report_mode"
    )
    kinds = controls[2].multiselect(
        "Include", game_report.KINDS, default=game_report.KINDS, format_func=game_report.KIND_LABELS.get,
        key="report_kinds",
    )
    controls = st.columns([3, 2, 2, 1, 2])
    # Players are compared on season/range totals by default; team games per game.
    group_by = controls[0].radio(
        "Bars", game_report.GROUP_OPTIONS, horizontal=True,
        index=game_report.GROUP_OPTIONS.index(game_report.GROUP_PLAYER) if mode == "Players" else 0, key=f"report_group_by_{mode}",
    )
    box_layout = controls[1].radio(
        "Boxes", [game_report.LAYOUT_PACKED, game_report.LAYOUT_STACKED], horizontal=True,
        key="report_layout",
    )
    sort_by = controls[2].radio(
        "Order", game_report.SORT_OPTIONS, horizontal=True, key="report_sort_by",
        index=game_report.SORT_OPTIONS.index(game_report.SORT_CHRONO),
        help="Left to right within each position group: best net EPA first, or earliest game first "
             "(a bar spanning several games sorts by its first one).",
    )
    min_plays = controls[3].number_input(
        "Min plays", min_value=1, value=1, step=1, key="report_min_plays",
        help="Minimum plays (passes, targets, carries, scrambles, sacks and untargeted passes) for a bar to be shown.",
    )
    positions = controls[4].multiselect(
        "Positions", game_report.POSITION_GROUPS, default=game_report.POSITION_GROUPS,
        key="report_positions",
        help="Narrows the player chart and table to these position groups (from nflverse season rosters; "
             "FB/HB count as RB; Other is anyone else, e.g. linemen or defenders on trick plays).",
    )
    shade_qb = st.checkbox(
        "Shade by starting QB", value=False, key="report_shade_qb",
        help="Tints each bar by its team's starting QB in that game (the passer on the first dropback). "
             "A bar covering games with different starters is shaded gray as \"Several QBs\".",
    )
    if not seasons or not kinds or not positions:
        st.info("Select at least one season, one play type and one position.")
        return

    frames = []
    for season in sorted(seasons):
        try:
            frames.append(load_player_segments(int(season)))
        except Exception as error:  # season not published yet, network issue, ...
            st.warning(f"Could not load {season} play-by-play: {error}")
    frames = [f for f in frames if not f.empty]
    if not frames:
        st.info("No completed games found for the selected seasons.")
        return
    segments = pd.concat(frames, ignore_index=True)
    segments = segments[segments["kind"].isin(kinds)]
    if segments.empty:
        st.info("No plays of the selected types.")
        return

    if mode == "Single game":
        pbp = pd.concat([load_pbp(int(season)) for season in sorted(seasons)
                         if int(season) in set(segments["season"])], ignore_index=True)
        selected = render_single_game(pbp, segments)
        if selected is None:
            return
    elif mode == "Team games":
        catalog = game_report.team_game_catalog(segments)
        labels = catalog["label"].tolist()
        chosen = st.multiselect(
            "Team games (offense)", labels, default=labels[:1], key="report_team_games",
            help="Pick any mix of teams and weeks; each team's targets and carries in that game are shown.",
        )
        picked = catalog[catalog["label"].isin(chosen)]
        selected = game_report.select_team_games(segments, picked[["game_id", "team"]].values)
        if picked["game_id"].nunique() == 1:
            game_id = picked["game_id"].iloc[0]
            plays = game_flow.game_plays(load_pbp(int(picked["season"].iloc[0])), game_id)
            selected = render_drive_filter(selected, game_id, game_flow.drive_summary(plays))
    else:
        catalog = game_report.player_game_catalog(segments)
        players = (
            catalog.groupby("player_id")
            .agg(player_name=("player_name", "first"), teams=("team", lambda s: "/".join(dict.fromkeys(s))),
                 position=("position", lambda s: s.mode().iloc[0]),
                 touches=("targets", "sum"), rushes=("rushes", "sum"),
                 scrambles=("scrambles", "sum"), sacks=("sacks", "sum"), untargeted=("untargeted", "sum"),
                 passes=("passes", "sum"))
            .assign(touches=lambda d: d["touches"] + d["rushes"] + d["scrambles"] + d["sacks"]
                    + d["untargeted"] + d["passes"])
            .sort_values("touches", ascending=False)
        )
        player_labels = {
            pid: f"{r.player_name} ({r.teams} {r.position})" for pid, r in players.iterrows()
        }
        chosen_players = st.multiselect(
            "Players", list(player_labels), format_func=player_labels.get, key="report_players",
        )
        weeks = game_report.week_options(segments)
        week_labels = list(weeks)
        if len(week_labels) > 1:
            start_label, end_label = st.select_slider(
                "Week range", options=week_labels, value=(week_labels[0], week_labels[-1]),
                # Reset to the full range whenever the season selection changes.
                key="report_week_range_" + "_".join(str(season) for season in sorted(seasons)),
                help="Each player's bar totals every target and carry in this range.",
            )
        else:
            start_label = end_label = week_labels[0]
        options = game_report.games_in_range(
            catalog[catalog["player_id"].isin(chosen_players)], weeks[start_label], weeks[end_label]
        )
        with st.expander("Exclude specific games", expanded=False):
            excluded = st.multiselect(
                "Games to leave out", options["label"].tolist(), key="report_excluded_games",
            )
        picked = options[~options["label"].isin(excluded)]
        selected = game_report.select_player_games(segments, picked[["player_id", "game_id"]].values)

    if selected.empty:
        st.info("Pick at least one team game or player game to draw the report.")
        return

    selected = game_report.filter_positions(selected, group_by, positions)
    if selected.empty:
        st.info("No players at the selected positions in the selection.")
        return
    selected = game_report.filter_min_plays(selected, group_by, int(min_plays))
    if selected.empty:
        st.info(f"No players with at least {int(min_plays)} plays in the selection.")
        return
    table = game_report.category_table(selected, group_by, sort_by)

    render_player_charts(selected, group_by, box_layout, sort_by, shade_qb)
    with st.expander("Table view", expanded=False):
        st.dataframe(table, use_container_width=True)




main()
