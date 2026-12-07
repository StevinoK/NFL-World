from __future__ import annotations

import base64
import io
import unittest

import pandas as pd

from nflsim.dashboard import week_export as we

# 1x1 white PNG
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC"
)


class ClosingNumbersTest(unittest.TestCase):
    def test_line_names_the_favorite(self):
        # nflverse spread_line is the home margin: positive means the home team is favored.
        self.assertEqual(we.line_text("DEN", "MIA", 16.5, 37.5), "DEN −16.5 · Total 37.5")
        self.assertEqual(we.line_text("NE", "BUF", -8.5, 44.5), "BUF −8.5 · Total 44.5")
        self.assertEqual(we.line_text("NE", "BUF", -3.0, None), "BUF −3")
        self.assertEqual(we.line_text("NE", "BUF", 0.0, 40.0), "Pick'em · Total 40")
        self.assertEqual(we.line_text("NE", "BUF", None, float("nan")), "Not available")

    def test_moneyline_odds_remove_the_vig(self):
        self.assertAlmostEqual(we.implied_probability(-150), 0.6)
        self.assertAlmostEqual(we.implied_probability(150), 0.4)
        home = we.no_vig_home_probability(-150, 130)
        self.assertAlmostEqual(home, 0.6 / (0.6 + 100 / 230))
        self.assertEqual(we.odds_text("NE", "BUF", -150, 130), f"NE {home:.1%} · BUF {1 - home:.1%}")

    def test_odds_fall_back_to_spread_win_probability(self):
        text = we.odds_text("NE", "BUF", None, float("nan"), spread_home_wp=0.25)
        self.assertEqual(text, "BUF 75.0% · NE 25.0%")
        self.assertEqual(we.odds_text("NE", "BUF"), "Not available")

    def test_final_lists_the_winner_first(self):
        self.assertEqual(we.final_text("NE", "BUF", 26, 24), "NE 26, BUF 24")
        self.assertEqual(we.final_text("NE", "BUF", 10, 24), "BUF 24, NE 10")
        self.assertEqual(we.final_text("NE", "BUF", 20, 20), "BUF 20, NE 20 (tie)")


def week_pbp() -> pd.DataFrame:
    rows = []
    for game_id, home, away, date, start, score in (
        ("2026_13_KC_LA", "LA", "KC", "2026-12-06", "12/6/26, 16:25:30", (10, 17)),
        ("2026_13_DET_ATL", "ATL", "DET", "2026-12-03", "12/3/26, 20:15:00", (12, 20)),
        ("2026_12_SF_NYG", "NYG", "SF", "2026-11-29", "11/29/26, 13:00:00", (33, 23)),
    ):
        for play_id in (1, 2):
            rows.append({
                "season": 2026, "season_type": "REG", "week": int(game_id[5:7]), "game_id": game_id,
                "play_id": play_id, "home_team": home, "away_team": away, "game_date": date,
                "start_time": start, "total_home_score": score[0] if play_id == 2 else 0,
                "total_away_score": score[1] if play_id == 2 else 0, "spread_line": 1.5, "total_line": 43.5,
                "vegas_home_wp": 0.55,
            })
    return pd.DataFrame(rows)


class WeekGamesTest(unittest.TestCase):
    def test_weeks_most_recent_first(self):
        self.assertEqual(list(we.week_choices(week_pbp())), ["2026 W13", "2026 W12"])

    def test_games_in_kickoff_order_with_final_scores(self):
        games = we.week_games(week_pbp(), 2026, "REG", 13)
        self.assertEqual(games["game_id"].tolist(), ["2026_13_DET_ATL", "2026_13_KC_LA"])
        self.assertEqual(games["total_away_score"].tolist(), [20, 17])

    def test_header_prefers_schedule_numbers(self):
        pbp = week_pbp()
        game = we.week_games(pbp, 2026, "REG", 13).iloc[1]
        plays = pbp[pbp["game_id"] == game["game_id"]]
        schedule = pd.Series({"spread_line": 2.5, "total_line": 44.0, "home_moneyline": -130,
                              "away_moneyline": 110})
        title, subtitle, facts = we.game_header(game, plays, schedule, {"KC": "Kansas City Chiefs"})
        self.assertEqual(title, "Kansas City Chiefs at LA")
        self.assertEqual(subtitle, "2026 Week 13 · Sunday, December 6, 2026")
        facts = dict(facts)
        self.assertEqual(facts["Final"], "KC 17, LA 10")
        self.assertEqual(facts["Closing line"], "LA −2.5 · Total 44")
        home = we.no_vig_home_probability(-130, 110)
        self.assertEqual(facts["Implied Win Probability"], f"LA {home:.1%} · KC {1 - home:.1%}")

    def test_header_without_schedule_uses_play_by_play(self):
        pbp = week_pbp()
        game = we.week_games(pbp, 2026, "REG", 13).iloc[1]
        _, _, facts = we.game_header(game, pbp[pbp["game_id"] == game["game_id"]])
        facts = dict(facts)
        self.assertEqual(facts["Closing line"], "LA −1.5 · Total 43.5")
        self.assertEqual(facts["Implied Win Probability"], "LA 55.0% · KC 45.0%")


class SplitTest(unittest.TestCase):
    def test_quarterbacks_get_their_own_chart(self):
        segments = pd.DataFrame({"position": ["QB", "WR", "RB", "TE", "Other", "QB"]})
        qbs, others = we.split_player_segments(segments)
        self.assertEqual(qbs.index.tolist(), [0, 5])
        self.assertEqual(others["position"].tolist(), ["WR", "RB", "TE", "Other"])

    def test_week_suffix_is_dropped_from_player_labels(self):
        self.assertEqual(we._WEEK_IN_LABEL.sub(r"\1", "P.Mahomes<br>KC W13 v LA"), "P.Mahomes<br>KC")
        self.assertEqual(we._WEEK_IN_LABEL.sub(r"\1", "J.Allen<br>BUF W19P v KC"), "J.Allen<br>BUF")


class DocumentTest(unittest.TestCase):
    def test_one_section_per_game_with_notes_and_separate_player_charts(self):
        from docx import Document

        swings = [
            we.SwingRow(1, "A", "#2a78d6", "Punt", "Q1 15:00", "A.Back run for 2 yards", -0.041),
            we.SwingRow(2, "B", "#eb6834", "Touchdown", "Q1 9:12", "B.Qb deep pass to C.Wr for 40 yards", 0.21),
        ]
        sections = [
            we.GameSection(f"Game {n}", "2026 Week 13", [("Final", "A 1, B 0"), ("Closing line", "A −3")], [
                we.ChartImage(we.CHART_WP, PNG), we.ChartImage(we.CHART_QB, PNG, 3.0),
                we.ChartImage(we.CHART_SKILL, PNG),
            ], swings)
            for n in (1, 2)
        ]
        data = we.build_week_document("2026 Week 13 game report", "2 games", sections)
        document = Document(io.BytesIO(data))
        headings = [(p.style.name, p.text) for p in document.paragraphs if p.style.name.startswith("Heading")]
        self.assertEqual(headings, [
            ("Heading 1", "Game 1"), ("Heading 2", "Game flow"),
            ("Heading 2", "Biggest win-probability play of each drive"), ("Heading 2", "Quarterbacks"),
            ("Heading 2", "Running backs, receivers and tight ends"),
            ("Heading 1", "Game 2"), ("Heading 2", "Game flow"),
            ("Heading 2", "Biggest win-probability play of each drive"), ("Heading 2", "Quarterbacks"),
            ("Heading 2", "Running backs, receivers and tight ends"),
        ])
        # Per game: notes boxes above and below the graphics and the drive swing table between them.
        self.assertEqual(len(document.tables), 6)
        swing_table = document.tables[1]
        self.assertEqual([c.text for c in swing_table.rows[0].cells], list(we.SWING_HEADERS))
        self.assertEqual([c.text for c in swing_table.rows[2].cells],
                         ["2", "\u25A0 B", "Touchdown", "Q1 9:12", "B.Qb deep pass to C.Wr for 40 yards", "+21.0%"])
        # No grid: only bottom rules, and the swing cells are tinted green / red.
        xml = swing_table._tbl.xml
        self.assertNotIn("Table Grid", xml)
        self.assertIn(f'w:fill="{we.swing_fill(0.21)}"', xml)
        self.assertIn(f'w:fill="{we.swing_fill(-0.041)}"', xml)
        self.assertEqual(len(document.inline_shapes), 6)
        game_two = next(p for p in document.paragraphs if p.text == "Game 2")
        self.assertTrue(game_two.paragraph_format.page_break_before)
        self.assertIn("Closing line: A −3", [p.text for p in document.paragraphs])

    def test_swing_fill(self):
        self.assertIsNone(we.swing_fill(0.0))
        self.assertIsNone(we.swing_fill(float("nan")))
        gain, loss = we.swing_fill(0.3), we.swing_fill(-0.3)
        self.assertGreater(int(gain[2:4], 16), int(gain[0:2], 16))  # green
        self.assertGreater(int(loss[0:2], 16), int(loss[2:4], 16))  # red
        # Bigger swings are darker.
        self.assertLess(sum(int(we.swing_fill(0.3)[i:i + 2], 16) for i in (0, 2, 4)),
                        sum(int(we.swing_fill(0.05)[i:i + 2], 16) for i in (0, 2, 4)))

    def test_filename(self):
        self.assertEqual(we.document_filename(2026, "REG", 3), "game_report_2026_week03.docx")
        self.assertEqual(we.document_filename(2026, "POST", 19), "game_report_2026_week19_playoffs.docx")


if __name__ == "__main__":
    unittest.main()
