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
        self.assertIn("Biggest play", table.columns)
        biggest = drives.set_index("seq")["big_play_epa"]
        for seq, drive in drives.set_index("seq").iterrows():
            counted = gf.counted_plays(self.plays)
            in_drive = counted[counted["fixed_drive"] == drive["drive"]]["epa"]
            self.assertAlmostEqual(abs(biggest[seq]), in_drive.abs().max())

    def test_short_play(self) -> None:
        self.assertEqual(
            gf.short_play("(14:54) (Shotgun) 1-C.Ward pass short right to 14-C.Tate for 83 yards, TOUCHDOWN.", touchdown=1),
            "C.Ward pass to C.Tate for 83 yards · TD")
        self.assertEqual(
            gf.short_play("(8:50) 8-M.Mariota sacked at WAS 49 for -5 yards (11-J.Johnson). FUMBLES (11-J.Johnson), "
                          "RECOVERED by TEN-23-K.Winston at WAS 45.", fumble_lost=1),
            "M.Mariota sacked for -5 yards · Fumble lost")
        self.assertEqual(
            gf.short_play("(13:08) (Shotgun) 16-T.DeVito pass short middle to 82-E.Raridon for 61 yards, TOUCHDOWN. The Replay "
                          "Official reviewed the runner broke the plane ruling, and the play was REVERSED. (Shotgun) 16-T.DeVito "
                          "pass short middle to 82-E.Raridon to BUF 1 for 60 yards (47-C.Benford)."),
            "T.DeVito pass to E.Raridon for 60 yards")
        self.assertEqual(gf.short_play("(5:00) 1-A.Bb pass short left to 2-C.Dd for 5 yards, TOUCHDOWN. The Replay Official "
                                       "reviewed the pass completion ruling, and the play was Upheld.", touchdown=1),
                         "A.Bb pass to C.Dd for 5 yards · TD")
        self.assertEqual(gf.short_play("(3:12) 22-D.Henry right tackle to BAL 45 for 12 yards (55-A.Bee)."),
                         "D.Henry run for 12 yards")
        long = gf.short_play("(1:00) 1-A.Aaaaaaaaaa pass deep left to 2-B.Bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb to X 3 for 40 "
                             "yards and then a lot more words follow here", touchdown=1, width=40)
        self.assertLessEqual(len(long), 40)
        self.assertTrue(long.endswith("… · TD"))

    def test_figures(self) -> None:
        colors = {"HOM": "#2a78d6", "AWY": "#eb6834"}
        wp = gf.build_wp_figure(self.plays, colors["HOM"], colors["AWY"])
        line = wp.data[-1]
        self.assertEqual(line.y[-1], 1.0)  # home won 7-6: worm ends at 100%
        self.assertEqual(line.x[-1], 3660)
        lines = {trace.name: trace for trace in wp.data if trace.name in ("Neutral", "Spread-adjusted")}
        self.assertEqual(set(lines), {"Neutral", "Spread-adjusted"})
        self.assertAlmostEqual(lines["Spread-adjusted"].y[0], 0.55)
        self.assertAlmostEqual(lines["Neutral"].y[0], 0.5)
        worm = gf.build_epa_worm(self.plays, colors)
        finals = {trace.name: trace.y[-1] for trace in worm.data}
        self.assertAlmostEqual(finals["AWY offense"], -0.2)
        self.assertAlmostEqual(finals["HOM offense"], 2.4)
        for include_st in (False, True):
            drives = gf.drive_summary(self.plays, include_special_teams=include_st)
            segments = gf.drive_segments(self.plays, drives, include_st)
            # Every drive's boxes add up to its EPA.
            totals = segments.groupby("seq")["epa"].sum().reindex(drives["seq"], fill_value=0.0)
            np.testing.assert_allclose(totals.to_numpy(), drives["epa"].to_numpy())
            drive_fig = gf.build_drive_figure(drives, colors, segments)
            names = {t.name for t in drive_fig.data}
            self.assertIn("Drive EPA", names)
            self.assertIn("Penalty", names)  # the nullified holding play
            self.assertEqual("Special teams" in names, include_st)
            self.assertEqual(list(drive_fig.layout.xaxis.ticktext)[1], "HOM<br><b>TD</b>")
            # Packed boxes stay inside their drive's slot, so a click maps back to the drive.
            for trace in drive_fig.data:
                if trace.type == "bar" and trace.width is not None and len(trace.x) and max(trace.width) > 0:
                    self.assertTrue(all(abs(x - round(x)) < 0.5 for x in trace.x))

    def test_drive_filters(self) -> None:
        colors = {"HOM": "#2a78d6", "AWY": "#eb6834"}
        drives = gf.drive_summary(self.plays)
        self.assertEqual(gf.drive_half(drives["qtr"]).tolist(), ["1st half", "1st half", "Overtime"])
        self.assertEqual(gf.drive_outcomes(drives), ["TD", "Punt"])
        self.assertEqual(gf.filter_drives(drives, teams=["AWY"])["seq"].tolist(), [1, 3])
        self.assertEqual(gf.filter_drives(drives, halves=["Overtime"])["seq"].tolist(), [3])
        self.assertEqual(gf.filter_drives(drives, outcomes=["Punt"], halves=["1st half"])["seq"].tolist(), [1])
        self.assertEqual(len(gf.filter_drives(drives, [], [], [])), 3)
        # Filtered drives pack to x = 1..n; clicks map back through the shown set.
        shown = gf.filter_drives(drives, teams=["AWY"])
        segments = gf.drive_segments(self.plays, drives)
        fig = gf.build_drive_figure(shown, colors, segments)
        self.assertEqual(list(fig.layout.xaxis.tickvals), [1, 2])
        bars = [t for t in fig.data if t.type == "bar" and t.width is not None and max(t.width, default=0) > 0]
        self.assertTrue(bars)
        self.assertTrue(all(0.5 < x < 2.5 for t in bars for x in t.x))
        self.assertEqual(gf.drive_at_x(shown, [2.1, 1.9, 7]), [shown["drive"].iloc[1]])
        self.assertEqual(gf.drive_at_x(shown, [0.8]), [shown["drive"].iloc[0]])

    def test_catalog_and_colors(self) -> None:
        cat = gf.game_catalog(sample_game())
        self.assertEqual(cat["label"].tolist(), ["2025 W1 · AWY 6 @ HOM 7"])
        colors = gf.distinct_team_colors("HOM", "AWY", {"HOM": "#002244", "AWY": "#002244"},
                                         {"HOM": "#69be28"})
        self.assertEqual(colors, {"HOM": "#69be28", "AWY": "#002244"})


if __name__ == "__main__":
    unittest.main()
