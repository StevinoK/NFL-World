"""Single-game flow: win-probability worm, cumulative EPA worm and drive summary.

Works on nflverse play-by-play for one game. Used by the "Single game" view of
`game_sim_results_dashboard.py`; the per-player outcome chart lives in `game_report.py`.

Definitions:

* Game clock: seconds elapsed since kickoff, so overtime extends past 60:00
  (10-minute regular-season OT, 15-minute playoff OT, read from the data).
* Offensive plays: passes, runs, kneels, spikes and penalty-nullified scrimmage
  plays. Special-teams plays (kickoffs, punts, field goals, extra points and
  penalties on them) count only when ``include_special_teams`` is set. EPA is
  credited to ``posteam`` either way, as nflverse does.
* Win probability is nflverse's pre-snap ``home_wp`` (or ``vegas_home_wp``, which
  also uses the closing spread); the worm ends at the final result.
* Drives use nflverse ``fixed_drive``; drive EPA is the sum of EPA on the drive's
  counted plays.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

GAME_COLUMNS = [
    "season", "season_type", "week", "game_id", "play_id", "order_sequence", "home_team", "away_team",
    "posteam", "defteam", "qtr", "quarter_seconds_remaining", "game_seconds_remaining",
    "time", "desc", "play_type", "epa", "success", "yards_gained", "penalty",
    "home_wp", "vegas_home_wp", "total_home_score", "total_away_score",
    "fixed_drive", "fixed_drive_result", "drive_play_count", "drive_time_of_possession",
    "drive_first_downs", "drive_start_yard_line", "drive_game_clock_start",
    "touchdown", "interception", "fumble_lost",
]

OFFENSE_PLAY_TYPES = {"pass", "run", "qb_kneel", "qb_spike"}
SPECIAL_PLAY_TYPES = {"kickoff", "punt", "field_goal", "extra_point"}
_SPECIAL_DESC = r"\b(?:punts|kicks|field goal|extra point)\b"

RESULT_SHORT = {
    "Touchdown": "TD",
    "Field goal": "FG",
    "Punt": "Punt",
    "Turnover": "TO",
    "Turnover on downs": "Downs",
    "End of half": "Half",
    "Missed field goal": "Missed FG",
    "Opp touchdown": "Opp TD",
    "Safety": "Safety",
}


# ------------------------------------------------------------------ game selection


def game_catalog(pbp: pd.DataFrame) -> pd.DataFrame:
    """One row per game with final score and a display label, most recent first."""
    if pbp.empty:
        return pd.DataFrame(columns=["game_id", "label"])
    order = "order_sequence" if "order_sequence" in pbp else "play_id"
    last = pbp.sort_values(["game_id", order]).groupby("game_id").tail(1)
    cat = last[["game_id", "season", "season_type", "week", "home_team", "away_team",
                "total_home_score", "total_away_score"]].copy()
    cat = cat.sort_values(["season", "week", "game_id"], ascending=[False, False, True]).reset_index(drop=True)
    suffix = np.where(cat["season_type"] == "REG", "", " (P)")
    cat["label"] = [
        f"{int(r.season)} W{int(r.week)}{s} · {r.away_team} {int(r.total_away_score)} @ "
        f"{r.home_team} {int(r.total_home_score)}"
        for r, s in zip(cat.itertuples(), suffix)
    ]
    return cat


def game_plays(pbp: pd.DataFrame, game_id: str) -> pd.DataFrame:
    """Plays of one game in order, with elapsed game seconds and play-kind flags."""
    plays = pbp[pbp["game_id"] == game_id]
    order = "order_sequence" if "order_sequence" in plays and plays["order_sequence"].notna().all() else "play_id"
    plays = plays.sort_values(order, kind="stable").copy()
    # A few source rows carry a stale clock; never let game time run backwards.
    plays["elapsed"] = elapsed_seconds(plays).cummax()
    desc = plays["desc"].astype(str)
    is_no_play = plays["play_type"].eq("no_play")
    special = plays["play_type"].isin(SPECIAL_PLAY_TYPES) | (
        is_no_play & desc.str.contains(_SPECIAL_DESC, case=False, regex=True)
    )
    plays["is_special"] = special
    plays["is_offense"] = (plays["play_type"].isin(OFFENSE_PLAY_TYPES) | is_no_play) & ~special
    return plays


def elapsed_seconds(plays: pd.DataFrame) -> pd.Series:
    """Seconds since kickoff; overtime periods continue past 3600."""
    qtr = plays["qtr"].astype(float)
    qsr = plays["quarter_seconds_remaining"].astype(float)
    regulation = (qtr - 1) * 900 + (900 - qsr)
    # OT length differs (600 regular season, 900 playoffs): take each period's start value.
    ot_len = plays.groupby(qtr)["quarter_seconds_remaining"].transform("max").astype(float)
    overtime = 3600 + (qtr - 5) * 900 + (ot_len - qsr)
    return pd.Series(np.where(qtr <= 4, regulation, overtime), index=plays.index)


def counted_plays(plays: pd.DataFrame, include_special_teams: bool = False) -> pd.DataFrame:
    mask = plays["is_offense"] | (plays["is_special"] if include_special_teams else False)
    return plays[mask & plays["epa"].notna() & plays["posteam"].notna()]


# --------------------------------------------------------------------------- drives


def drive_summary(plays: pd.DataFrame, include_special_teams: bool = False) -> pd.DataFrame:
    """One row per offensive drive, in game order."""
    counted = counted_plays(plays, include_special_teams)
    scrimmage = plays[plays["is_offense"] & plays["posteam"].notna() & plays["fixed_drive"].notna()]
    if scrimmage.empty:
        return pd.DataFrame(columns=["drive", "seq", "team", "label"])
    first = scrimmage.groupby("fixed_drive").head(1).set_index("fixed_drive")
    agg = scrimmage.groupby("fixed_drive").agg(
        team=("posteam", lambda s: s.mode().iloc[0]),
        start_elapsed=("elapsed", "min"),
        end_elapsed=("elapsed", "max"),
        yards=("yards_gained", lambda s: float(s.fillna(0).sum())),
        success_rate=("success", "mean"),
    )
    epa = counted.groupby("fixed_drive")["epa"].agg(["sum", "size"])
    drives = agg.join(epa).rename(columns={"sum": "epa", "size": "epa_plays"})
    drives["epa"] = drives["epa"].fillna(0.0)
    drives["epa_plays"] = drives["epa_plays"].fillna(0).astype(int)
    drives["epa_per_play"] = drives["epa"] / drives["epa_plays"].where(drives["epa_plays"] > 0)
    drives["qtr"] = first["qtr"].astype(int)
    drives["clock"] = first["drive_game_clock_start"].fillna(first["time"])
    drives["start"] = first["drive_start_yard_line"]
    drives["plays"] = first["drive_play_count"]
    drives["top"] = first["drive_time_of_possession"]
    drives["first_downs"] = first["drive_first_downs"]
    drives["result"] = first["fixed_drive_result"].fillna("")
    drives = drives.sort_values("start_elapsed").reset_index().rename(columns={"fixed_drive": "drive"})
    drives["drive"] = drives["drive"].astype(int)
    drives["seq"] = np.arange(1, len(drives) + 1)
    drives["result_short"] = drives["result"].map(RESULT_SHORT).fillna(drives["result"])
    drives["label"] = [
        f"{r.seq}. {r.team} Q{r.qtr} {r.clock} · {r.result_short or '—'} · {r.epa:+.1f} EPA"
        for r in drives.itertuples()
    ]
    return drives


HALVES = ("1st half", "2nd half", "Overtime")


def drive_half(qtr: pd.Series) -> pd.Series:
    """Half a drive started in, from its first play's quarter."""
    q = qtr.astype(int)
    return pd.Series(np.where(q <= 2, HALVES[0], np.where(q <= 4, HALVES[1], HALVES[2])), index=qtr.index)


def drive_outcomes(drives: pd.DataFrame) -> List[str]:
    """Short results present in the game, in the order RESULT_SHORT lists them."""
    present = set(drives["result_short"].fillna("").replace("", "—")) if len(drives) else set()
    known = [r for r in RESULT_SHORT.values() if r in present]
    return known + sorted(present - set(known))


def filter_drives(
    drives: pd.DataFrame,
    teams: Optional[Sequence[str]] = None,
    halves: Optional[Sequence[str]] = None,
    outcomes: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Drives on offense for ``teams``, starting in ``halves``, ending in ``outcomes``
    (short results); an empty or missing choice keeps everything. Keeps game numbering."""
    keep = pd.Series(True, index=drives.index)
    if teams:
        keep &= drives["team"].isin(teams)
    if halves:
        keep &= drive_half(drives["qtr"]).isin(halves)
    if outcomes:
        keep &= drives["result_short"].fillna("").replace("", "—").isin(outcomes)
    return drives[keep]


def drive_at_x(drives: pd.DataFrame, xs: Iterable[float]) -> List[int]:
    """Drive ids at chart x positions of ``build_drive_figure(drives, ...)``."""
    ids = drives["drive"].tolist()
    picks = {int(round(float(x))) for x in xs}
    return [ids[p - 1] for p in sorted(picks) if 1 <= p <= len(ids)]


def drive_table(drives: pd.DataFrame) -> pd.DataFrame:
    """Display version of ``drive_summary``."""
    table = drives[[
        "seq", "team", "qtr", "clock", "start", "plays", "yards", "first_downs", "top",
        "result", "epa", "epa_per_play", "success_rate",
    ]].rename(columns={
        "seq": "Drive", "team": "Team", "qtr": "Q", "clock": "Clock", "start": "Start",
        "plays": "Plays", "yards": "Yards", "first_downs": "1st downs", "top": "TOP",
        "result": "Result", "epa": "EPA", "epa_per_play": "EPA/play", "success_rate": "Success",
    })
    table["Yards"] = table["Yards"].astype(int)
    return table.set_index("Drive").round({"EPA": 2, "EPA/play": 2, "Success": 2})


# -------------------------------------------------------------------------- figures


def _quarter_axis(fig: go.Figure, end: float) -> None:
    ticks = [0, 900, 1800, 2700, 3600]
    labels = ["Q1", "Q2", "Q3", "Q4", "End"]
    if end > 3600:
        labels[-1] = "OT"
    for x in ticks[1:4] + ([3600] if end > 3600 else []):
        fig.add_vline(x=x, line=dict(color="rgba(128,128,128,0.35)", width=1, dash="dot"))
    fig.update_xaxes(tickmode="array", tickvals=ticks, ticktext=labels, range=[0, max(end, 3600)],
                     showgrid=False, zeroline=False)


def _hover_text(plays: pd.DataFrame) -> List[str]:
    from nflsim.dashboard.game_report import _hover_desc  # shared wrapper for long descriptions

    return [
        f"Q{int(q)} {t} · {pt or ''}<br>{_hover_desc(d)}"
        for q, t, pt, d in zip(plays["qtr"], plays["time"], plays["posteam"].fillna(""), plays["desc"])
    ]


def build_wp_figure(
    plays: pd.DataFrame,
    home_color: str,
    away_color: str,
    spread_adjusted: bool = False,
    height: int = 340,
) -> go.Figure:
    """Home win probability over game time, filled toward whichever team leads."""
    home, away = plays["home_team"].iloc[0], plays["away_team"].iloc[0]
    column = "vegas_home_wp" if spread_adjusted else "home_wp"
    wp_plays = plays[plays[column].notna()]
    x = wp_plays["elapsed"].to_numpy(dtype=float)
    wp = wp_plays[column].to_numpy(dtype=float)
    hover = _hover_text(wp_plays)
    final_home = plays["total_home_score"].iloc[-1]
    final_away = plays["total_away_score"].iloc[-1]
    end = float(plays["elapsed"].max())
    final_wp = 1.0 if final_home > final_away else 0.0 if final_home < final_away else 0.5
    x = np.append(x, end)
    wp = np.append(wp, final_wp)
    hover.append(f"Final: {away} {int(final_away)} – {home} {int(final_home)}")

    fig = go.Figure()
    for team, color, clipped in (
        (home, home_color, np.maximum(wp, 0.5)),
        (away, away_color, np.minimum(wp, 0.5)),
    ):
        fig.add_trace(go.Scatter(x=x, y=np.full_like(wp, 0.5), mode="lines", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=x, y=clipped, mode="lines", line=dict(width=0, shape="hv"), fill="tonexty",
            fillcolor=_with_alpha(color, 0.28), hoverinfo="skip", name=f"{team} ahead", showlegend=False,
        ))
    fig.add_trace(go.Scatter(
        x=x, y=wp, mode="lines", line=dict(color="#3d3d3a", width=2, shape="hv"), name=f"{home} win %",
        text=hover, hovertemplate=f"{home} win %{{y:.0%}}<br>%{{text}}<extra></extra>", showlegend=False,
    ))
    fig.add_hline(y=0.5, line=dict(color="rgba(128,128,128,0.6)", width=1))
    _quarter_axis(fig, end)
    fig.update_layout(
        title=f"Win probability{' (spread-adjusted)' if spread_adjusted else ''}",
        height=height, margin=dict(t=50, b=30, l=60, r=60), hovermode="closest",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[0, 1], tickvals=[0, 0.25, 0.5, 0.75, 1],
                   ticktext=[f"{away} 100%", f"{away} 75%", "50%", f"{home} 75%", f"{home} 100%"],
                   gridcolor="rgba(128,128,128,0.15)", zeroline=False),
    )
    return fig


def build_epa_worm(
    plays: pd.DataFrame,
    colors: Dict[str, str],
    include_special_teams: bool = False,
    height: int = 340,
) -> go.Figure:
    """Cumulative EPA for each offense over game time."""
    counted = counted_plays(plays, include_special_teams)
    end = float(plays["elapsed"].max())
    fig = go.Figure()
    for team in (plays["away_team"].iloc[0], plays["home_team"].iloc[0]):
        own = counted[counted["posteam"] == team]
        x = np.concatenate([[0.0], own["elapsed"].to_numpy(dtype=float), [end]])
        cum = own["epa"].cumsum().to_numpy(dtype=float)
        y = np.concatenate([[0.0], cum, [cum[-1] if len(cum) else 0.0]])
        text = ["Kickoff"] + [
            f"{h}<br>Play EPA {e:+.2f}" for h, e in zip(_hover_text(own), own["epa"])
        ] + ["End"]
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", name=f"{team} offense", line=dict(color=colors[team], width=2.5, shape="hv"),
            text=text, hovertemplate=f"<b>{team}</b> cumulative %{{y:+.1f}} EPA<br>%{{text}}<extra></extra>",
        ))
        fig.add_annotation(x=end, y=y[-1], text=f"{team} {y[-1]:+.1f}", showarrow=False, xanchor="left",
                           xshift=6, font=dict(size=12))
    fig.add_hline(y=0, line=dict(color="rgba(128,128,128,0.6)", width=1))
    _quarter_axis(fig, end)
    fig.update_layout(
        title="Cumulative EPA" + (" (incl. special teams)" if include_special_teams else " (offense)"),
        height=height, margin=dict(t=50, b=30, l=60, r=70), hovermode="closest",
        plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
        yaxis=dict(title="EPA", gridcolor="rgba(128,128,128,0.15)", zeroline=False),
    )
    return fig


# Drive bars reuse the player chart's outcome boxes. Each scrimmage play is counted once:
# passes as the QB's (air/YAC split), runs, scrambles, sacks and untargeted passes. Plays
# that split can't place (kneels, unparsed penalties, special teams when included) get
# "Penalty", "Other" or "Special teams", so a bar's boxes always add up to the drive's EPA.
EXTRA_CATEGORY_COLORS = {"Other": "#c3c2b7", "Special teams": "#3d3d3a"}


def _drive_categories() -> List[str]:
    from nflsim.dashboard import game_report as gr

    return list(gr.CATEGORIES) + list(EXTRA_CATEGORY_COLORS)


def drive_segments(plays: pd.DataFrame, drives: pd.DataFrame, include_special_teams: bool = False) -> pd.DataFrame:
    """One row per outcome box of every counted play, tagged with its drive's ``seq``."""
    from nflsim.dashboard import game_report as gr

    counted = counted_plays(plays, include_special_teams)
    counted = counted[counted["fixed_drive"].notna()]
    kinds = (gr.KIND_PASS, gr.KIND_RUSH, gr.KIND_SCRAMBLE, gr.KIND_SACK, gr.KIND_UNTARGETED)
    seg = gr.build_player_segments(counted, kinds=kinds)
    seg = seg[seg["play_id"].isin(counted["play_id"])]
    rest = counted[~counted["play_id"].isin(seg["play_id"])]
    if not rest.empty:
        td = rest["touchdown"].fillna(0).astype(float) > 0
        td_team = rest["td_team"] if "td_team" in rest else rest["posteam"]
        extra = pd.DataFrame({
            "play_id": rest["play_id"], "drive": rest["fixed_drive"], "team": rest["posteam"],
            "qtr": rest["qtr"], "time": rest["time"], "desc": rest["desc"], "epa": rest["epa"].astype(float),
            "category": np.where(rest["is_special"], "Special teams",
                                 np.where(rest["play_type"].eq("no_play"), "Penalty", "Other")),
            "td": np.where(~td, "none", np.where(td_team.eq(rest["posteam"]), "offense", "defense")),
        })
        seg = pd.concat([seg, extra], ignore_index=True)
    seq = dict(zip(drives["drive"].astype(int), drives["seq"]))
    seg = seg.assign(seq=seg["drive"].astype(float).astype(int).map(seq))
    return seg[seg["seq"].notna()].reset_index(drop=True)


def build_drive_figure(
    drives: pd.DataFrame,
    colors: Dict[str, str],
    segments: Optional[pd.DataFrame] = None,
    height: int = 400,
    plot_width_px: float = 1100.0,
) -> go.Figure:
    """Bar per drive in game order, built from per-play outcome boxes (area = EPA) as in the
    player chart. Each drive's slot is tinted with the offense's color, the axis names the
    offense and the result, and the diamond (offense color) marks the drive's net EPA."""
    from nflsim.dashboard import game_report as gr

    categories = _drive_categories()
    category_colors = {**gr.CATEGORY_COLORS, **EXTRA_CATEGORY_COLORS}
    fig = go.Figure()
    if drives.empty:
        fig.update_layout(title="EPA per drive", height=height)
        return fig
    # Drives sit at x = 1..n in game order, so a filtered set packs together; the drive
    # number (``seq``) stays in the hover. ``drive_at_x`` maps a clicked x back to the drive.
    drives = drives.reset_index(drop=True).assign(pos=np.arange(1, len(drives) + 1))
    pos_of = dict(zip(drives["seq"].astype(int), drives["pos"]))
    seg = segments if segments is not None else pd.DataFrame(columns=["seq", "epa", "category", "td"])
    seg = seg[(seg["epa"].astype(float) != 0) & seg["seq"].isin(list(pos_of))].copy()
    seg["positive"] = seg["epa"] > 0
    seg["unit_label"] = seg["seq"].astype(int).map(pos_of).astype(str)

    ups = seg[seg["positive"]].groupby("seq")["epa"].sum()
    downs = seg[~seg["positive"]].groupby("seq")["epa"].sum()
    top = max(float(ups.max()) if len(ups) else 0.0, float(drives["epa"].max()), 0.5)
    bottom = min(float(downs.min()) if len(downs) else 0.0, float(drives["epa"].min()), -0.5)
    pad = 0.05 * (top - bottom)
    y_range = [bottom - pad, top + 2.5 * pad]  # headroom for the quarter labels

    for r in drives.itertuples():
        fig.add_shape(type="rect", xref="x", yref="paper", x0=r.pos - 0.5, x1=r.pos + 0.5, y0=0, y1=1,
                      fillcolor=_with_alpha(colors.get(r.team, "#8f8e88"), 0.10), line=dict(width=0), layer="below")

    if not seg.empty:
        order = [str(p) for p in drives["pos"]]  # slot i holds position i + 1
        plot_height_px = height - 80 - 70
        rects = gr.pack_segments(seg, order, px_per_x=plot_width_px / len(order),
                                 px_per_y=plot_height_px / (y_range[1] - y_range[0]), categories=categories)
        rects[["x0", "x1"]] += 1
        teams = drives.set_index("seq")["team"]
        outline = 1.2 if seg.groupby("seq").size().max() <= 20 else 0.6
        for category in categories:
            part = rects[rects["category"] == category]
            if part.empty:
                continue
            # Plotly draws the legend swatch from the first bar; keep that one unpatterned.
            part = part.sort_values("td", key=lambda s: s.ne("none"), kind="stable")
            custom = np.stack([
                [f"Drive {int(q)} · {teams[q]}" for q in part["seq"]],
                [f"Q{int(q)} {t}" if pd.notna(q) else "" for q, t in zip(part["qtr"], part["time"])],
                [gr._hover_desc(d) for d in part["desc"]],
                np.where(part["td"] == "none", "", np.where(part["td"] == "offense", " · TD", " · Defensive TD")),
                [f"{e:+.2f}" for e in part["epa"]],
            ], axis=-1)
            fig.add_trace(go.Bar(
                name=category, legendgroup=category,
                x=(part["x0"] + part["x1"]) / 2, y=part["y1"] - part["y0"], base=part["y0"],
                width=part["x1"] - part["x0"],
                marker=dict(color=category_colors[category], line=dict(color="rgba(255,255,255,0.85)", width=outline),
                            pattern=dict(shape=[gr.TD_PATTERNS[t] for t in part["td"]], fillmode="overlay",
                                         fgcolor="rgba(255,255,255,0.9)", size=6, solidity=0.3)),
                customdata=custom,
                hovertemplate=("<b>%{customdata[0]}</b> · %{customdata[1]}<br>" + category
                               + ": %{customdata[4]} EPA%{customdata[3]}<br><br>%{customdata[2]}<extra></extra>"),
            ))
        for td_kind, label in (("offense", "Touchdown"), ("defense", "Defensive TD (return)")):
            if (seg["td"] == td_kind).any():
                fig.add_trace(go.Bar(
                    name=label, x=[1], y=[0], base=[0], width=[0], hoverinfo="skip",
                    marker=dict(color="rgba(0,0,0,0)", line=dict(color="#8f8e88", width=1),
                                pattern=dict(shape=gr.TD_PATTERNS[td_kind], fillmode="replace", fgcolor="#52514e", size=6)),
                ))

    # Net drive EPA: a diamond in the offense's color, with the drive summary on hover.
    custom = np.stack([
        drives["team"], drives["qtr"], drives["clock"].astype(str), drives["start"].fillna("").astype(str),
        drives["plays"].fillna(0).astype(int), drives["yards"].astype(int), drives["top"].fillna("").astype(str),
        drives["result"], drives["epa_per_play"].fillna(0.0).round(2), (drives["success_rate"].fillna(0) * 100).round(0),
        drives["seq"],
    ], axis=-1)
    fig.add_trace(go.Scatter(
        name="Drive EPA", x=drives["pos"], y=drives["epa"], mode="markers", customdata=custom,
        marker=dict(symbol="diamond", size=10, color=[colors.get(t, "#0b0b0b") for t in drives["team"]],
                    line=dict(color="white", width=2)),
        hovertemplate=(
            "<b>%{customdata[0]}</b> drive %{customdata[10]} · Q%{customdata[1]} %{customdata[2]}<br>"
            "Start %{customdata[3]} · %{customdata[4]} plays, %{customdata[5]} yds, TOP %{customdata[6]}<br>"
            "%{customdata[7]}<br>EPA %{y:+.2f} (%{customdata[8]:+.2f}/play) · success %{customdata[9]:.0f}%"
            "<extra></extra>"
        ),
    ))

    # Quarter starts: a dotted divider and a small label.
    firsts = drives.groupby("qtr")["pos"].min()
    for qtr, pos in firsts.items():
        if pos > 1:
            fig.add_vline(x=pos - 0.5, line=dict(color="rgba(128,128,128,0.45)", width=1, dash="dot"))
        fig.add_annotation(x=pos - 0.45, y=1.0, yref="paper", yanchor="top", text="OT" if qtr > 4 else f"Q{qtr}",
                           showarrow=False, xanchor="left", font=dict(size=11, color="#8f8e88"))
    fig.add_hline(y=0, line=dict(color="#52514e", width=1.5))
    ticktext = [f"{r.team}<br><b>{r.result_short or '—'}</b>" for r in drives.itertuples()]
    fig.update_layout(
        title=dict(text="EPA per drive", y=0.97), height=height, barmode="overlay", hovermode="closest",
        margin=dict(t=80, b=50, l=60, r=20), plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=11)),
        xaxis=dict(tickmode="array", tickvals=drives["pos"].tolist(), ticktext=ticktext, tickfont=dict(size=10),
                   tickangle=0, range=[0.4, len(drives) + 0.6], showgrid=False, zeroline=False),
        yaxis=dict(title="EPA (box area ∝ EPA)", range=y_range, gridcolor="rgba(128,128,128,0.15)", zeroline=False),
    )
    return fig


def _with_alpha(color: str, alpha: float) -> str:
    color = color.lstrip("#")
    if len(color) != 6:
        return f"rgba(128,128,128,{alpha})"
    r, g, b = (int(color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def distinct_team_colors(
    home: str, away: str, primary: Dict[str, str], secondary: Dict[str, str],
    fallback_home: str = "#2a78d6", fallback_away: str = "#eb6834",
) -> Dict[str, str]:
    """Team colors for a matchup, switching the home team to its secondary color if both
    primaries are too close to tell apart (e.g. two navy teams)."""
    away_color = primary.get(away) or fallback_away
    home_color = primary.get(home) or fallback_home
    if _distance(home_color, away_color) < 90:
        alt = secondary.get(home)
        home_color = alt if alt and _distance(alt, away_color) >= 90 else fallback_home
        if _distance(home_color, away_color) < 90:
            away_color = fallback_away
    return {home: home_color, away: away_color}


def _distance(a: str, b: str) -> float:
    try:
        ca = [int(a.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
        cb = [int(b.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    except ValueError:
        return 255.0
    return float(np.sqrt(sum((x - y) ** 2 for x, y in zip(ca, cb))))
