"""Word export of the game report: every game played so far in one week, one section per game.

Each game section has a title, the final score, the closing line and the implied win probability, a notes box
above and below the graphics, and the graphics themselves: win probability (with the spread-implied win probability
as a second line), cumulative EPA, EPA per drive, a table of each drive's biggest win-probability play, and the
player EPA chart split into a quarterback chart and an RB/WR/TE chart.

Closing numbers:

* Line: nflverse ``spread_line`` (home margin; positive means the home team was favored) and ``total_line``.
* Implied win probability: the schedule's closing moneylines with the vig removed (each side's implied probability divided
  by their sum). When moneylines are missing, nflverse's spread-based ``vegas_home_wp`` on the game's first play.

Charts become PNGs through plotly's kaleido engine; the document is written with python-docx.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from nflsim.dashboard import game_flow, game_report

# Extra play-by-play columns the export needs on top of the page's own.
EXPORT_COLUMNS = ["game_date", "start_time", "spread_line", "total_line"]

CHART_WP = "Win probability"
CHART_EPA_WORM = "Cumulative EPA"
CHART_DRIVES = "EPA per drive"
CHART_DRIVE_SWINGS = "Biggest WP play per drive"
CHART_QB = "QB EPA"
CHART_SKILL = "RB / WR / TE EPA"
CHARTS = [CHART_WP, CHART_EPA_WORM, CHART_DRIVES, CHART_DRIVE_SWINGS, CHART_QB, CHART_SKILL]
# Word headings the charts are grouped under, in document order.
GROUP_FLOW = "Game flow"
CHART_GROUPS = {
    CHART_WP: GROUP_FLOW, CHART_EPA_WORM: GROUP_FLOW, CHART_DRIVES: GROUP_FLOW,
    CHART_DRIVE_SWINGS: "Biggest win-probability play of each drive",
    CHART_QB: "Quarterbacks", CHART_SKILL: "Running backs, receivers and tight ends",
}

PAGE_WIDTH_IN = 7.0  # letter paper with 0.75" margins
IMAGE_WIDTH_PX = 1000  # charts are drawn this wide and placed at PAGE_WIDTH_IN
IMAGE_SCALE = 2
FONT_SIZE = 13
NOTE_LINES = 4


@dataclass
class ChartImage:
    chart: str
    png: bytes
    width_in: float = PAGE_WIDTH_IN


@dataclass
class GameSection:
    title: str
    subtitle: str
    facts: List[Tuple[str, str]]
    charts: List[ChartImage] = field(default_factory=list)
    # Rows of (drive, team, result, WP swing, play) for the biggest win-probability play of each drive.
    drive_swings: List[Tuple[str, str, str, str, str]] = field(default_factory=list)


# ------------------------------------------------------------------ games and closing numbers


def week_choices(pbp: pd.DataFrame) -> Dict[str, Tuple[int, str, int]]:
    """{label: (season, season_type, week)} for every week in ``pbp``, most recent first."""
    if pbp.empty:
        return {}
    weeks = pbp[["season", "season_type", "week"]].drop_duplicates().dropna()
    weeks = weeks.sort_values(["season", "week"], ascending=False)
    return {
        game_report.week_label(int(r.season), int(r.week), r.season_type): (int(r.season), r.season_type, int(r.week))
        for r in weeks.itertuples()
    }


def week_games(pbp: pd.DataFrame, season: int, season_type: str, week: int) -> pd.DataFrame:
    """Games of one week found in ``pbp`` (so already played), in kickoff order, with final scores."""
    in_week = pbp[(pbp["season"] == season) & (pbp["season_type"] == season_type) & (pbp["week"] == week)]
    games = game_flow.game_catalog(in_week)
    if games.empty:
        return games
    first = in_week.groupby("game_id").first()
    date = pd.to_datetime(first["game_date"], errors="coerce") if "game_date" in first else None
    start = (pd.to_datetime(first["start_time"], format="%m/%d/%y, %H:%M:%S", errors="coerce")
             if "start_time" in first else None)
    games["_date"] = games["game_id"].map(date) if date is not None else pd.NaT
    games["_start"] = games["game_id"].map(start) if start is not None else pd.NaT
    games = games.sort_values(["_date", "_start", "game_id"], na_position="last")
    return games.drop(columns=["_date", "_start"]).reset_index(drop=True)


def implied_probability(moneyline: object) -> float:
    """Win probability implied by an American moneyline (vig included)."""
    try:
        value = float(moneyline)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(value) or value == 0:
        return float("nan")
    return -value / (-value + 100) if value < 0 else 100 / (value + 100)


def no_vig_home_probability(home_moneyline: object, away_moneyline: object) -> float:
    home, away = implied_probability(home_moneyline), implied_probability(away_moneyline)
    if not (np.isfinite(home) and np.isfinite(away)):
        return float("nan")
    return home / (home + away)


def _number(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if np.isfinite(number) else float("nan")


def _fmt_line(value: float) -> str:
    text = f"{abs(value):.1f}".rstrip("0").rstrip(".")
    return f"{'−' if value > 0 else '+'}{text}"


def line_text(home: str, away: str, spread_line: object, total_line: object) -> str:
    """'BUF −8.5 · Total 44.5' from nflverse's home-margin spread and the total."""
    spread, total = _number(spread_line), _number(total_line)
    parts = []
    if np.isfinite(spread):
        if spread == 0:
            parts.append("Pick'em")
        else:
            favorite = home if spread > 0 else away
            parts.append(f"{favorite} {_fmt_line(abs(spread))}")
    if np.isfinite(total):
        parts.append(f"Total {total:g}")
    return " · ".join(parts) if parts else "Not available"


def odds_text(home: str, away: str, home_moneyline: object = None, away_moneyline: object = None,
              spread_home_wp: object = None) -> str:
    """Implied win probability, favorite first ("LA 52.0% · KC 48.0%"): from the closing moneylines without the
    vig, else from nflverse's spread-based win probability."""
    home_p = no_vig_home_probability(home_moneyline, away_moneyline)
    if not np.isfinite(home_p):
        home_p = _number(spread_home_wp)
    if not np.isfinite(home_p):
        return "Not available"
    sides = sorted(((home, home_p), (away, 1 - home_p)), key=lambda side: -side[1])
    return " · ".join(f"{team} {p:.1%}" for team, p in sides)


def final_text(home: str, away: str, home_score: object, away_score: object) -> str:
    home_score, away_score = int(home_score), int(away_score)
    if home_score == away_score:
        return f"{away} {away_score}, {home} {home_score} (tie)"
    winner, loser = ((home, home_score), (away, away_score)) if home_score > away_score else (
        (away, away_score), (home, home_score))
    return f"{winner[0]} {winner[1]}, {loser[0]} {loser[1]}"


def game_header(
    game: pd.Series,
    plays: pd.DataFrame,
    schedule_row: Optional[pd.Series] = None,
    team_names: Optional[Dict[str, str]] = None,
) -> Tuple[str, str, List[Tuple[str, str]]]:
    """(title, subtitle, facts) for one game from its catalog row, plays and schedule row."""
    team_names = team_names or {}
    home, away = game["home_team"], game["away_team"]
    title = f"{team_names.get(away) or away} at {team_names.get(home) or home}"
    week = game_report.week_label(int(game["season"]), int(game["week"]), game["season_type"])
    date = pd.to_datetime(plays["game_date"].dropna().iloc[0], errors="coerce") if (
        "game_date" in plays and plays["game_date"].notna().any()) else pd.NaT
    subtitle = week.replace(" W", " Week ") + (f" · {date:%A, %B} {date.day}, {date.year}" if pd.notna(date) else "")

    schedule_row = schedule_row if schedule_row is not None else pd.Series(dtype=object)

    def pick(column: str) -> object:
        if pd.notna(schedule_row.get(column)):
            return schedule_row[column]
        if column in plays and plays[column].notna().any():
            return plays[column].dropna().iloc[0]
        return None

    spread_wp = plays["vegas_home_wp"].dropna().iloc[0] if (
        "vegas_home_wp" in plays and plays["vegas_home_wp"].notna().any()) else None
    facts = [
        ("Final", final_text(home, away, game["total_home_score"], game["total_away_score"])),
        ("Closing line", line_text(home, away, pick("spread_line"), pick("total_line"))),
        ("Implied Win Probability", odds_text(
            home, away, schedule_row.get("home_moneyline"), schedule_row.get("away_moneyline"), spread_wp)),
    ]
    return title, subtitle, facts


# ------------------------------------------------------------------------- figures


def split_player_segments(segments: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(quarterbacks, everyone else) by roster position group."""
    is_qb = segments["position"].eq("QB")
    return segments[is_qb], segments[~is_qb]


_WEEK_IN_LABEL = re.compile(r"(<br>\S+) W\d+P? v \S+$")


def _player_figure(segments: pd.DataFrame, title: str, layout: str, width: int, height: int) -> go.Figure:
    fig = game_report.build_epa_figure(
        segments, game_report.GROUP_PLAYER_GAME, title=title, layout=layout,
        plot_width_px=width - 100, height=height,
    )
    # One game per document section, so the "W13 v BUF" part of each player label is noise.
    ticktext = fig.layout.xaxis.ticktext
    if ticktext:
        fig.update_xaxes(ticktext=[_WEEK_IN_LABEL.sub(r"\1", label) for label in ticktext])
    return fig


def game_figures(
    plays: pd.DataFrame,
    segments: pd.DataFrame,
    colors: Dict[str, str],
    charts: Sequence[str] = tuple(CHARTS),
    layout: str = game_report.LAYOUT_PACKED,
    include_special_teams: bool = False,
) -> List[Tuple[str, go.Figure, float]]:
    """(chart, figure, width in inches) for one game, in CHARTS order; empty player charts are skipped."""
    home, away = plays["home_team"].iloc[0], plays["away_team"].iloc[0]
    matchup = f"{away} @ {home}"
    out: List[Tuple[str, go.Figure, float]] = []
    if CHART_WP in charts:
        fig = game_flow.build_wp_figure(plays, colors[home], colors[away], height=420)
        out.append((CHART_WP, fig, PAGE_WIDTH_IN))
    if CHART_EPA_WORM in charts:
        out.append((CHART_EPA_WORM, game_flow.build_epa_worm(
            plays, colors, include_special_teams=include_special_teams, height=420), PAGE_WIDTH_IN))
    if CHART_DRIVES in charts:
        drives = game_flow.drive_summary(plays, include_special_teams=include_special_teams)
        if not drives.empty:
            out.append((CHART_DRIVES, game_flow.build_drive_figure(drives, colors, height=440), PAGE_WIDTH_IN))
    qbs, others = split_player_segments(segments)
    if CHART_QB in charts and not qbs.empty:
        bars = qbs["player_id"].nunique()
        width = int(min(IMAGE_WIDTH_PX, 420 + 150 * bars))
        fig = _player_figure(qbs, f"QB EPA by outcome · {matchup}", layout, width, 560)
        out.append((CHART_QB, fig, PAGE_WIDTH_IN * width / IMAGE_WIDTH_PX))
    if CHART_SKILL in charts and not others.empty:
        fig = _player_figure(others, f"RB / WR / TE EPA by outcome · {matchup}", layout, IMAGE_WIDTH_PX, 640)
        out.append((CHART_SKILL, fig, PAGE_WIDTH_IN))
    for _, fig, _ in out:
        fig.update_layout(font=dict(size=FONT_SIZE), paper_bgcolor="white", plot_bgcolor="white")
    return out


class ImageExportError(RuntimeError):
    """Charts could not be turned into images (kaleido or Chrome missing)."""


KALEIDO_HELP = (
    "Saving charts as images needs the kaleido package (pip install -U kaleido). Kaleido 1.x draws with Google "
    "Chrome: if Chrome is not installed, run plotly_get_chrome once (or pip install kaleido==0.2.1 on plotly 5)."
)


class ImageRenderer:
    """Turns plotly figures into PNG bytes, keeping one kaleido browser open while in use when kaleido allows."""

    def __enter__(self) -> "ImageRenderer":
        self._server = False
        try:
            import kaleido  # noqa: F401
        except ImportError as error:
            raise ImageExportError(KALEIDO_HELP) from error
        start = getattr(kaleido, "start_sync_server", None)
        if start is not None:
            try:
                start(silence_warnings=True)
                self._server = True
            except Exception:
                self._server = False
        return self

    def __exit__(self, *exc) -> None:
        if self._server:
            import kaleido

            try:
                kaleido.stop_sync_server(silence_warnings=True)
            except Exception:
                pass

    def png(self, fig: go.Figure, width_px: int) -> bytes:
        import warnings

        import plotly.io as pio

        height = int(fig.layout.height or 500)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return pio.to_image(fig, format="png", width=width_px, height=height, scale=IMAGE_SCALE)
        except Exception as error:
            raise ImageExportError(f"{KALEIDO_HELP} ({type(error).__name__}: {error})") from error


# ------------------------------------------------------------------------- document


def _set_cell_border(cell, color: str = "A6A6A6", size: int = 6) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tc_pr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), str(size))
        element.set(qn("w:color"), color)
        borders.append(element)
    tc_pr.append(borders)


def _notes_box(document, label: str) -> None:
    from docx.shared import Pt, RGBColor

    heading = document.add_paragraph()
    run = heading.add_run(label)
    run.bold = True
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
    heading.paragraph_format.space_after = Pt(2)
    heading.paragraph_format.keep_with_next = True
    table = document.add_table(rows=1, cols=1)
    cell = table.cell(0, 0)
    _set_cell_border(cell)
    cell.paragraphs[0].text = ""
    for _ in range(NOTE_LINES - 1):
        cell.add_paragraph("")
    document.add_paragraph().paragraph_format.space_after = Pt(0)


SWING_HEADERS = ("Drive", "Team", "Result", "WP swing", "Play")
SWING_WIDTHS_IN = (0.5, 0.5, 0.85, 0.75, 4.4)


def drive_swing_rows(plays: pd.DataFrame, include_special_teams: bool = False) -> List[Tuple[str, str, str, str, str]]:
    """(drive, team, result, WP swing for the offense, "Q2 10:21 · play") for each drive of a game."""
    drives = game_flow.with_wp_swings(plays, game_flow.drive_summary(plays, include_special_teams))
    if drives.empty:
        return []
    rows = []
    for r in drives.itertuples():
        desc = r.swing_desc if isinstance(r.swing_desc, str) else ""
        play = f"Q{int(r.swing_qtr)} {r.swing_time} · {desc}" if desc else ""
        rows.append((str(r.seq), r.team, r.result or "—", game_flow.fmt_swing(r.swing), play))
    return rows


def _add_charts(document, charts: Sequence[ChartImage]) -> None:
    from docx.shared import Inches

    group = None
    for chart in charts:
        if CHART_GROUPS.get(chart.chart) != group:
            group = CHART_GROUPS.get(chart.chart)
            document.add_heading(group or chart.chart, level=2)
        picture = document.add_paragraph()
        picture.add_run().add_picture(io.BytesIO(chart.png), width=Inches(min(chart.width_in, PAGE_WIDTH_IN)))


def _fixed_column_widths(table, widths_in: Sequence[float]) -> None:
    """Word and LibreOffice honor column widths only with a fixed layout and a matching grid."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches

    tbl_pr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    for column, width in zip(table.columns, widths_in):
        column.width = Inches(width)


def _drive_swing_table(document, rows: Sequence[Tuple[str, str, str, str, str]]) -> None:
    from docx.shared import Inches, Pt

    table = document.add_table(rows=1, cols=len(SWING_HEADERS))
    table.style = "Table Grid"
    table.autofit = False
    _fixed_column_widths(table, SWING_WIDTHS_IN)
    for cell, text in zip(table.rows[0].cells, SWING_HEADERS):
        cell.paragraphs[0].add_run(text).bold = True
    for row in rows:
        cells = table.add_row().cells
        for cell, text in zip(cells, row):
            cell.paragraphs[0].add_run(text)
    for row in table.rows:
        for cell, width in zip(row.cells, SWING_WIDTHS_IN):
            cell.width = Inches(width)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    run.font.size = Pt(8)
    document.add_paragraph().paragraph_format.space_after = Pt(0)


def build_week_document(title: str, subtitle: str, sections: Iterable[GameSection]) -> bytes:
    """Word document (bytes): a cover line, then one page-separated section per game."""
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor

    document = Document()
    for section in document.sections:
        section.page_width, section.page_height = Inches(8.5), Inches(11)
        section.left_margin = section.right_margin = Inches(0.75)
        section.top_margin = section.bottom_margin = Inches(0.75)
    document.styles["Normal"].font.size = Pt(11)

    document.add_heading(title, level=0)
    cover = document.add_paragraph(subtitle)
    cover.runs[0].font.color.rgb = RGBColor(0x59, 0x59, 0x59)

    for n, game in enumerate(sections):
        heading = document.add_heading(game.title, level=1)
        if n > 0:
            heading.paragraph_format.page_break_before = True
        sub = document.add_paragraph(game.subtitle)
        if sub.runs:
            sub.runs[0].font.color.rgb = RGBColor(0x59, 0x59, 0x59)
            sub.runs[0].italic = True
        for label, value in game.facts:
            fact = document.add_paragraph()
            fact.paragraph_format.space_after = Pt(2)
            fact.add_run(f"{label}: ").bold = True
            fact.add_run(value)
        document.add_paragraph().paragraph_format.space_after = Pt(0)
        _notes_box(document, "Notes (before the graphics)")

        flow = [c for c in game.charts if CHART_GROUPS.get(c.chart) == GROUP_FLOW]
        players = [c for c in game.charts if CHART_GROUPS.get(c.chart) != GROUP_FLOW]
        _add_charts(document, flow)
        if game.drive_swings:
            document.add_heading(CHART_GROUPS[CHART_DRIVE_SWINGS], level=2)
            _drive_swing_table(document, game.drive_swings)
        _add_charts(document, players)
        if not game.charts and not game.drive_swings:
            document.add_paragraph("No graphics for this game.")
        _notes_box(document, "Notes (after the graphics)")

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def build_week_report(
    pbp: pd.DataFrame,
    segments: pd.DataFrame,
    games: pd.DataFrame,
    colors_for: Callable[[str, str], Dict[str, str]],
    schedule: Optional[pd.DataFrame] = None,
    team_names: Optional[Dict[str, str]] = None,
    charts: Sequence[str] = tuple(CHARTS),
    layout: str = game_report.LAYOUT_PACKED,
    min_plays: int = 1,
    include_special_teams: bool = False,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> bytes:
    """Word document with one section per row of ``games`` (from ``week_games``)."""
    schedule_rows = (schedule.drop_duplicates("game_id").set_index("game_id")
                     if schedule is not None and not schedule.empty and "game_id" in schedule else None)
    sections: List[GameSection] = []
    with ImageRenderer() as renderer:
        for n, (_, game) in enumerate(games.iterrows()):
            plays = game_flow.game_plays(pbp, game["game_id"])
            home, away = game["home_team"], game["away_team"]
            if progress is not None:
                progress(n, len(games), f"{away} @ {home}")
            schedule_row = (schedule_rows.loc[game["game_id"]]
                            if schedule_rows is not None and game["game_id"] in schedule_rows.index else None)
            title, subtitle, facts = game_header(game, plays, schedule_row, team_names)
            game_segments = segments[segments["game_id"] == game["game_id"]]
            game_segments = game_report.filter_min_plays(game_segments, game_report.GROUP_PLAYER_GAME, min_plays)
            figures = game_figures(plays, game_segments, colors_for(home, away), charts, layout,
                                   include_special_teams)
            images = [
                ChartImage(chart, renderer.png(fig, round(IMAGE_WIDTH_PX * width / PAGE_WIDTH_IN)), width)
                for chart, fig, width in figures
            ]
            swings = drive_swing_rows(plays, include_special_teams) if CHART_DRIVE_SWINGS in charts else []
            sections.append(GameSection(title, subtitle, facts, images, swings))
    if progress is not None:
        progress(len(games), len(games), "Writing the document")
    first = games.iloc[0] if not games.empty else None
    week = (game_report.week_label(int(first["season"]), int(first["week"]), first["season_type"]).replace(" W", " Week ")
            if first is not None else "")
    subtitle = f"{len(sections)} game{'s' if len(sections) != 1 else ''} · generated {pd.Timestamp.now():%B %d, %Y %I:%M %p}"
    return build_week_document(f"{week} game report".strip(), subtitle, sections)


def document_filename(season: int, season_type: str, week: int) -> str:
    suffix = "" if season_type == "REG" else "_playoffs"
    return f"game_report_{season}_week{week:02d}{suffix}.docx"
