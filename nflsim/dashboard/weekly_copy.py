"""The Game Report's weekly copy: a Word file with one section per game of a week to write under.

Built from the nflverse schedule. Each game gets a heading, a small table (Game, Time, Closing Line,
Imp Win %), the final score once it's played, then blank lines to type the write-up into.
"""

from __future__ import annotations

import io
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Pt, RGBColor

COLUMNS = ["Game", "Time", "Closing Line", "Imp Win %"]
WRITING_LINES = 8
MUTED = RGBColor(0x6B, 0x72, 0x80)


def _number(value) -> Optional[float]:
    value = pd.to_numeric(value, errors="coerce")
    return None if pd.isna(value) else float(value)


def kickoff(gameday, gametime) -> str:
    """'Sun Dec 21, 8:15 PM ET' from the schedule's date and Eastern kickoff time."""
    if pd.isna(gameday):
        return ""
    stamp = pd.to_datetime(f"{gameday} {gametime if isinstance(gametime, str) else ''}".strip(), errors="coerce")
    if pd.isna(stamp):
        return str(gameday)
    day = f"{stamp:%a %b} {stamp.day}"
    return day if not isinstance(gametime, str) else f"{day}, {stamp.hour % 12 or 12}:{stamp:%M %p} ET"


def closing_line(away: str, home: str, spread, total) -> str:
    """The schedule's spread is the home margin, so a positive line means the home team gives points."""
    spread, total = _number(spread), _number(total)
    parts = []
    if spread is not None:
        parts.append("PK" if spread == 0 else f"{home if spread > 0 else away} −{abs(spread):g}")
    if total is not None:
        parts.append(f"O/U {total:g}")
    return ", ".join(parts)


def _implied(moneyline: Optional[float]) -> Optional[float]:
    if moneyline is None or moneyline == 0:
        return None
    return 100 / (moneyline + 100) if moneyline > 0 else -moneyline / (-moneyline + 100)


def implied_win(away: str, home: str, away_moneyline, home_moneyline) -> str:
    """Both teams' win chances from the moneylines, with the bookmaker's margin taken out."""
    away_p, home_p = _implied(_number(away_moneyline)), _implied(_number(home_moneyline))
    if away_p is None or home_p is None:
        return ""
    whole = away_p + home_p
    return f"{away} {away_p / whole:.1%} / {home} {home_p / whole:.1%}"


def final_score(away: str, home: str, away_score, home_score) -> str:
    away_score, home_score = _number(away_score), _number(home_score)
    if away_score is None or home_score is None:
        return ""
    return f"Final: {away} {away_score:g}, {home} {home_score:g}"


def game_rows(schedule: pd.DataFrame) -> List[Dict[str, str]]:
    """One entry per scheduled game, in kickoff order: the table values and the final score once played."""
    frame = schedule.copy()
    for column in ("gameday", "gametime", "spread_line", "total_line", "home_moneyline", "away_moneyline", "away_score", "home_score"):
        if column not in frame.columns:
            frame[column] = np.nan
    frame = frame.assign(_kick=pd.to_datetime(frame["gameday"].astype(str) + " " + frame["gametime"].fillna("").astype(str), errors="coerce"))
    frame = frame.sort_values(["_kick", "away_team", "home_team"], kind="stable", na_position="last")
    rows = []
    for _, row in frame.iterrows():
        away, home = str(row["away_team"]), str(row["home_team"])
        rows.append({
            "Game": f"{away} @ {home}",
            "Time": kickoff(row["gameday"], row["gametime"]),
            "Closing Line": closing_line(away, home, row["spread_line"], row["total_line"]),
            "Imp Win %": implied_win(away, home, row["away_moneyline"], row["home_moneyline"]),
            "note": final_score(away, home, row["away_score"], row["home_score"]),
        })
    return rows


def build_docx(rows: List[Dict[str, str]], title: str, subtitle: str = "") -> bytes:
    document = Document()
    document.add_heading(title, level=0)
    if subtitle:
        _muted(document.add_paragraph(), subtitle)
    for row in rows:
        document.add_heading(row["Game"], level=1)
        table = document.add_table(rows=2, cols=len(COLUMNS))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for index, column in enumerate(COLUMNS):
            header = table.cell(0, index).paragraphs[0].add_run(column)
            header.bold = True
            table.cell(1, index).text = row[column] or "—"
        if row.get("note"):
            _muted(document.add_paragraph(), row["note"])
        for _ in range(WRITING_LINES):
            document.add_paragraph()
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _muted(paragraph, text: str) -> None:
    run = paragraph.add_run(text)
    run.font.size = Pt(9)
    run.font.color.rgb = MUTED
