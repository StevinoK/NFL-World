from __future__ import annotations

import io

import pandas as pd
from docx import Document

from nflsim.dashboard.weekly_copy import WRITING_LINES, build_docx, closing_line, game_rows, implied_win, kickoff


def test_line_and_time_formats():
    assert closing_line("NE", "KC", 9.5, 42.5) == "KC \u22129.5, O/U 42.5"
    assert closing_line("DEN", "LV", -3.5, None) == "DEN \u22123.5"
    assert closing_line("A", "B", 0, 40) == "PK, O/U 40"
    assert implied_win("NE", "KC", 414, -548) == "NE 18.7% / KC 81.3%"
    assert implied_win("NE", "KC", None, -548) == ""
    assert kickoff("2026-12-21", "20:15") == "Mon Dec 21, 8:15 PM ET"
    assert kickoff("2026-12-20", "13:00") == "Sun Dec 20, 1:00 PM ET"


def test_docx_has_a_section_per_game_in_kickoff_order():
    schedule = pd.DataFrame([
        {"game_id": "2026_15_NE_KC", "week": 15, "away_team": "NE", "home_team": "KC", "gameday": "2026-12-21",
         "gametime": "20:15", "spread_line": 9.5, "total_line": 42.5, "home_moneyline": -548, "away_moneyline": 414,
         "away_score": None, "home_score": None},
        {"game_id": "2026_15_DEN_LV", "week": 15, "away_team": "DEN", "home_team": "LV", "gameday": "2026-12-20",
         "gametime": "16:25", "spread_line": -3.5, "total_line": 43.5, "home_moneyline": 169, "away_moneyline": -203,
         "away_score": 24, "home_score": 17},
    ])
    rows = game_rows(schedule)
    assert [row["Game"] for row in rows] == ["DEN @ LV", "NE @ KC"]
    assert rows[0]["note"] == "Final: DEN 24, LV 17"
    assert rows[1]["note"] == ""

    document = Document(io.BytesIO(build_docx(rows, "Week 15 game report", "2026 season, 2 games")))
    headings = [p.text for p in document.paragraphs if p.style.name.startswith("Heading") or p.style.name == "Title"]
    assert headings == ["Week 15 game report", "DEN @ LV", "NE @ KC"]
    assert len(document.tables) == 2
    table = document.tables[1]
    assert [cell.text for cell in table.rows[0].cells] == ["Game", "Time", "Closing Line", "Imp Win %"]
    assert [cell.text for cell in table.rows[1].cells] == ["NE @ KC", "Mon Dec 21, 8:15 PM ET", "KC −9.5, O/U 42.5", "NE 18.7% / KC 81.3%"]
    blank = sum(1 for p in document.paragraphs if not p.text)
    assert blank >= 2 * WRITING_LINES
