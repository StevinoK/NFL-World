from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from nflsim.dashboard import game_flow as gf


def row(seq: int, **kw) -> dict:
    base = {
        "season": 2025, "season_type": "REG", "week": 1, "game_id": "G", "play_id": seq * 10,
        "order_sequence": seq, "home_team": "HOM", "away_team": "AWY", "posteam": "AWY",
        "defteam": "HOM", "qtr": 1, "quarter_seconds_remaining": 900, "game_seconds_remaining": 3600,
        "time": "15:00", "desc": "play", "play_type": "run", "epa": 0.0, "success": 0.0,
        "yards_gained": 0.0, "penalty": 0.0, "home_wp": 0.5, "vegas_home_wp": 0.55,
        "total_home_score": 0, "total_away_score": 0, "fixed_drive": 1, "fixed_drive_result": "Punt",
        "drive_play_count": 3, "drive_time_of_possession": "2:00", "drive_first_downs": 0,
        "drive_start_yard_line": "AWY 25", "drive_game_clock_start": "15:00",
        "touchdown": 0.0, "interception": 0.0, "fumble_lost": 0.0,
    }
    base.update(kw)
    return base


def sample_game() -> pd.DataFrame:
    rows = [
        row(1, play_type="kickoff", desc="HOM kicks 65 yards", epa=0.3, quarter_seconds_remaining=900),
        row(2, epa=0.5, success=1.0, yards_gained=6, quarter_seconds_remaining=880),
        # Listed before seq 2 by play_id: order_sequence must win.
        row(3, play_id=5, play_type="pass", epa=-1.0, yards_gained=0, quarter_seconds_remaining=860),
        row(4, play_type="punt", desc="AWY punts 45 yards", epa=-0.2, quarter_seconds_remaining=850),
        row(5, posteam="HOM", defteam="AWY", fixed_drive=2, fixed_drive_result="Touchdown",
            play_type="pass", epa=2.0, success=1.0, yards_gained=40, qtr=2, quarter_seconds_remaining=300,
            touchdown=1.0, total_home_score=7, home_wp=0.6, drive_game_clock_start="05:10",
            drive_start_yard_line="HOM 40"),
        row(6, posteam="HOM", defteam="AWY", fixed_drive=2, fixed_drive_result="Touchdown",
            play_type="no_play", desc="PENALTY on AWY, Defensive Holding - No Play.", epa=0.4, penalty=1.0,
            qtr=2, quarter_seconds_remaining=290, total_home_score=7, home_wp=0.7),
        row(7, posteam="HOM", defteam="AWY", fixed_drive=2, play_type="extra_point", desc="kicks extra point",
            epa=0.1, qtr=2, quarter_seconds_remaining=290, total_home_score=7, home_wp=0.72),
        # Overtime (regular season, 10 minutes).
        row(8, fixed_drive=3, play_type="run", epa=0.2, qtr=5, quarter_seconds_remaining=600,
            total_home_score=7, home_wp=0.4, drive_game_clock_start="10:00"),
        row(9, fixed_drive=3, play_type="run", epa=0.1, qtr=5, quarter_seconds_remaining=540,
            total_home_score=7, total_away_score=6, home_wp=0.45),
    ]
    return pd.DataFrame(rows)


class GameFlowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.plays = gf.game_plays(sample_game(), "G")

    def test_order_and_elapsed_clock(self) -> None:
        self.assertEqual(self.plays["order_sequence"].tolist(), list(range(1, 10)))
        self.assertEqual(self.plays["elapsed"].tolist(), [0, 20, 40, 50, 1500, 1510, 1510, 3600, 3660])

    def test_offense_and_special_teams_flags(self) -> None:
        flags = self.plays.set_index("order_sequence")
        self.assertEqual(flags.loc[[1, 4, 7], "is_special"].tolist(), [True, True, True])
        self.assertEqual(flags.loc[[2, 3, 5, 6, 8, 9], "is_offense"].all(), True)
        self.assertFalse(flags.loc[[1, 4, 7], "is_offense"].any())

    def test_drive_summary(self) -> None:
        drives = gf.drive_summary(self.plays)
        self.assertEqual(drives["team"].tolist(), ["AWY", "HOM", "AWY"])
        self.assertEqual(drives["seq"].tolist(), [1, 2, 3])
        np.testing.assert_allclose(drives["epa"], [-0.5, 2.4, 0.3])
        self.assertEqual(drives.loc[1, "result_short"], "TD")
        self.assertAlmostEqual(drives.loc[0, "success_rate"], 0.5)
        with_st = gf.drive_summary(self.plays, include_special_teams=True)
        np.testing.assert_allclose(with_st["epa"], [-0.4, 2.5, 0.3])
        self.assertIn("2. HOM Q2 05:10 · TD · +2.4 EPA", drives["label"].tolist())
        table = gf.drive_table(drives)
        self.assertEqual(list(table.index), [1, 2, 3])

    def test_figures(self) -> None:
        colors = {"HOM": "#2a78d6", "AWY": "#eb6834"}
        wp = gf.build_wp_figure(self.plays, colors["HOM"], colors["AWY"])
        line = next(trace for trace in wp.data if trace.name == "Win probability")
        self.assertEqual(line.y[-1], 1.0)  # home won 7-6: worm ends at 100%
        self.assertEqual(line.x[-1], 3660)
        worm = gf.build_epa_worm(self.plays, colors)
        finals = {trace.name: trace.y[-1] for trace in worm.data}
        self.assertAlmostEqual(finals["AWY offense"], -0.2)
        self.assertAlmostEqual(finals["HOM offense"], 2.4)
        drive_fig = gf.build_drive_figure(gf.drive_summary(self.plays), colors)
        self.assertEqual({t.name for t in drive_fig.data}, {"HOM", "AWY"})
        # Bars are narrower than one drive slot, so neighbouring drives never overlap.
        self.assertTrue(all(t.width == gf.DRIVE_BAR_WIDTH < 1 for t in drive_fig.data))

    def test_wp_figure_draws_both_win_probability_lines(self) -> None:
        wp = gf.build_wp_figure(self.plays, "#2a78d6", "#eb6834")
        lines = {trace.name: trace for trace in wp.data if trace.showlegend is not False}
        self.assertEqual(set(lines), {"Win probability", "Spread-implied win probability"})
        np.testing.assert_allclose(lines["Spread-implied win probability"].y, [0.55] * 9 + [1.0])
        self.assertEqual(lines["Win probability"].y[-1], 1.0)

    def test_biggest_wp_play_per_drive(self) -> None:
        plays = self.plays.copy()
        plays.loc[plays["order_sequence"] == 3, "desc"] = "(14:20) (Shotgun) 1-A.Qb pass incomplete"
        drives = gf.with_wp_swings(plays, gf.drive_summary(plays))
        # Drive 1 (AWY): flat at 0.5 until the HOM touchdown drive, so the punt hands HOM +10 points;
        # seen by AWY that is a -10% swing.
        first = drives.iloc[0]
        self.assertAlmostEqual(first["swing"], -0.1)
        self.assertEqual(first["swing_desc"], "AWY punts 45 yards")
        # Drive 2 (HOM): 0.6 -> 0.7 on the nullified play and 0.72 -> 0.4 on the extra point.
        second = drives.iloc[1]
        self.assertAlmostEqual(second["swing"], -0.32)
        self.assertEqual(second["swing_qtr"], 2)
        # Drive 3 (AWY, the last): 0.45 -> final result (home won), seen by AWY.
        self.assertAlmostEqual(drives.iloc[2]["swing"], -0.55)
        self.assertEqual(gf.short_play_text("(14:20) (Shotgun) 1-A.Qb pass incomplete"), "A.Qb pass incomplete")
        table = gf.drive_table(drives)
        self.assertEqual(table.loc[2, "Biggest WP swing"], "−32.0%")
        self.assertEqual(table.loc[1, "Swing play"], "Q1 15:00 · AWY punts 45 yards")

    def test_play_text_is_cleaned(self) -> None:
        cases = {
            "(10:21) (Shotgun) 15-P.Mahomes pass short left to 4-R.Rice to KC 42 for 13 yards (3-K.Curl).":
                "P.Mahomes short pass to R.Rice for 13 yards",
            "(11:21) 17-J.Allen pass short left to 4-J.Cook pushed ob at BUF 35 for 12 yards (32-T.Simpson).":
                "J.Allen short pass to J.Cook for 12 yards",
            "(4:56) (No Huddle, Shotgun) 17-D.Jones sacked at IND 20 for -4 yards (44-T.Walker).":
                "D.Jones sacked for −4 yards",
            "(7:20) 92-H.Mevis 48 yard field goal is No Good, Wide Left, Center-49-J.Cardona, Holder-42-E.Evans.":
                "H.Mevis 48 yard field goal is no good, wide left",
            "(6:44) 3-J.Fox punts 44 yards to ATL 12, Center-49-H.Hatten. 14-O.Zaccheaus to ATL 16 for 4 yards "
            "(25-J.Saylors).": "J.Fox punts 44 yards. O.Zaccheaus returns for 4 yards",
            "(13:19) 33-J.Williams up the middle to DAL 23 for 6 yards (30-H.Wohler). PENALTY on DAL-89-B.Spann-Ford, "
            "Offensive Holding, 8 yards, enforced at DAL 17 - No Play.":
                "J.Williams run for 6 yards. Penalty on DAL: Offensive Holding, no play",
            "(4:26) (Shotgun) 22-J.Croskey-Merritt left tackle for 48 yards, TOUCHDOWN NULLIFIED by Penalty. "
            "PENALTY on WAS, Illegal Formation, 5 yards, enforced at SEA 48 - No Play.":
                "J.Croskey-Merritt run for 48 yards. Penalty on WAS: Illegal Formation, no play",
            "(2:02) 11-C.Wentz pass deep left to 18-J.Jefferson for 39 yards, TOUCHDOWN. Penalty on GB-90-L.Van Ness, "
            "Defensive Offside, declined.": "C.Wentz deep pass to J.Jefferson for 39 yards, touchdown",
            "(5:15) (Shotgun) 16-T.Lawrence pass short left to 12-T.Hunter to JAX 48 for -3 yards (24-M.Starks). "
            "FUMBLES (24-M.Starks), RECOVERED by BAL-40-T.Buchanan at 50.":
                "T.Lawrence short pass to T.Hunter for −3 yards. Fumbles, recovered by T.Buchanan",
            "(1:47) 9-J.Burrow pass deep right to 5-T.Higgins to TB 45 for 33 yards (27-Z.McCollum). Tampa Bay "
            "challenged the pass completion ruling, and the play was REVERSED. 9-J.Burrow pass incomplete deep right "
            "to 5-T.Higgins (27-Z.McCollum).": "J.Burrow incomplete deep pass to T.Higgins",
            "(3:49) 1-C.Ward pass incomplete short right to 5-E.Ayomanor. Tennessee challenged the incomplete pass "
            "ruling, and the play was Upheld. The ruling on the field stands. (Timeout #1.)":
                "C.Ward incomplete short pass to E.Ayomanor",
            "(8:53) 77-B.Jones reported in as eligible. 33-J.Williams left guard for 1 yard, TOUCHDOWN.":
                "J.Williams run for 1 yard, touchdown",
        }
        for desc, expected in cases.items():
            self.assertEqual(gf.short_play_text(desc), expected)
        self.assertEqual(gf.short_play_text("(0:04) 9-M.Stafford kneels to LA 34 for -1 yards."),
                         "M.Stafford kneels for −1 yard")
        self.assertEqual(gf.fmt_clock("05:12"), "5:12")
        self.assertEqual(gf.fmt_clock("10:00"), "10:00")

    def test_catalog_and_colors(self) -> None:
        cat = gf.game_catalog(sample_game())
        self.assertEqual(cat["label"].tolist(), ["2025 W1 · AWY 6 @ HOM 7"])
        colors = gf.distinct_team_colors("HOM", "AWY", {"HOM": "#002244", "AWY": "#002244"},
                                         {"HOM": "#69be28"})
        self.assertEqual(colors, {"HOM": "#69be28", "AWY": "#002244"})


if __name__ == "__main__":
    unittest.main()
