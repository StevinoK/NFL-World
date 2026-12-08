import io

import numpy as np
import pandas as pd
import pytest

from nflsim.dfs import draftkings as dk
from nflsim.dfs import showdown as sd
from nflsim.dfs.contest import Contest, draft_contests, omega_over, portfolio_omega
from nflsim.dfs.field_model import FieldModel

PLAYERS = [  # name, team, position, FLEX salary, simulated mean (None: not simulated)
    ("Aaron Alpha", "HOU", "QB", 10000, 18), ("Ben Bravo", "HOU", "WR", 9000, 14), ("Carl Charlie", "HOU", "RB", 8000, 12),
    ("Dan Delta", "HOU", "WR", 6000, 8), ("Ed Echo", "HOU", "TE", 4000, 5), ("Fred Fox", "HOU", "WR", 1000, None),
    ("Gus Golf", "PIT", "QB", 9600, 16), ("Hal Hotel", "PIT", "RB", 8800, 13), ("Ian India", "PIT", "WR", 7000, 10),
    ("Jon Juliet", "PIT", "WR", 5000, 7), ("Ken Kilo", "PIT", "TE", 3600, 4), ("Lou Lima", "PIT", "RB", 2000, 2),
    ("Mo Kick", "HOU", "K", 5000, 8), ("Ned Kick", "PIT", "K", 4800, 8), ("Ozzie Kick", "PIT", "K", 4000, None),
    ("Texans", "HOU", "DST", 4400, 6), ("Steelers", "PIT", "DST", 4200, 7),
]


def salary_file(out=("Dan Delta",)) -> pd.DataFrame:
    rows, pid = [], 1000
    for slot, mult in (("CPT", 1.5), ("FLEX", 1.0)):
        for name, team, pos, salary, _ in PLAYERS:
            pid += 1
            rows.append({"Position": pos, "Name + ID": f"{name} ({pid})", "Name": name, "ID": pid, "Roster Position": slot,
                         "Salary": int(round(salary * mult, -2)), "Game Info": "HOU@PIT 12/06/2026 08:20PM ET",
                         "TeamAbbrev": team, "AvgPointsPerGame": 10.0, "Status": "O" if name in out else ""})
    return pd.DataFrame(rows)


def run_folder(tmp_path, sims=200, game="2026_13_HOU_PIT"):
    rng = np.random.default_rng(0)
    rows = []
    for s in range(1, sims + 1):
        for name, team, pos, _, mean in PLAYERS:
            if mean is None or name in ("Ozzie Kick",):
                continue
            label = f"{team} Defense" if pos == "DST" else f"{team} Kicker" if pos == "K" else name
            rows.append({"game_id": game, "simulation": s, "team": team, "player_name": label,
                         "position": pos if pos in ("K", "DST") else pos + "1", "fantasy_points": max(0.0, rng.normal(mean, 5))})
    pd.DataFrame(rows).to_csv(tmp_path / "players.csv", index=False)
    pd.DataFrame({"game_id": game, "simulation": range(1, sims + 1), "home_team": "PIT", "away_team": "HOU",
                  "home_score": 24.0, "away_score": 20.0}).to_csv(tmp_path / "games.csv", index=False)
    return tmp_path


def test_prices_keys_one_kicker_per_team_and_out():
    p = sd.prices_from_salaries(salary_file())
    flex = p[~p.captain].set_index("Name")
    assert flex.loc["Steelers Defense", "short_name"] == "PIT.Defense" and flex.loc["Ned Kick", "short_name"] == "PIT.Kicker"
    assert "Ozzie Kick" not in flex.index and flex.loc["Dan Delta", "out"] and not flex.loc["Ben Bravo", "out"]
    assert sd.game_teams(salary_file()) == ("HOU", "PIT")


def test_slate_blends_means_and_zeroes_unsimulated_and_out_players(tmp_path):
    folder = run_folder(tmp_path)
    assert sd.find_game(folder, ("PIT", "HOU")) == "2026_13_HOU_PIT" and sd.find_game(folder, ("DAL", "SEA")) is None
    cons = pd.Series({"Aar.Alpha": 22.0, "Ben.Bravo": 10.0, "Fre.Fox": 6.0})
    S = sd.load_slate(1, "HOU @ PIT", salary_file(), folder, "2026_13_HOU_PIT", cons, ["Test"], blend=0.25)
    assert S.mean["Aar.Alpha"] == pytest.approx(0.25 * S.ours["Aar.Alpha"] + 0.75 * 22.0, rel=1e-4)
    assert S.mean["Car.Charlie"] == pytest.approx(S.ours["Car.Charlie"])           # no consensus: ours
    assert S.mean["Fre.Fox"] == 0 and not S.matched["Fre.Fox"] and S.field_mean["Fre.Fox"] == 0   # unsimulated: no field
    assert S.field_mean["Aar.Alpha"] == pytest.approx(22.0 + 0.65 * (S.mean["Aar.Alpha"] - 22.0), rel=1e-4)
    assert S.field_mean["Car.Charlie"] == pytest.approx(S.mean["Car.Charlie"])
    assert S.sims["Dan.Delta"].max() == 0 and S.field_mean["Dan.Delta"] == 0      # Out
    assert S.favored == "PIT" and S.matched["PIT.Kicker"] and S.matched["HOU.Defense"]


def test_enumerated_lineups_follow_the_rules(tmp_path):
    S = sd.load_slate(1, "HOU @ PIT", salary_file(), run_folder(tmp_path), "2026_13_HOU_PIT", pd.Series(dtype=float), [])
    L = sd.enumerate_lineups(S, 40_000)
    p = S.prices
    assert len(L) and p.captain.to_numpy()[L[:, 0]].all() and not p.captain.to_numpy()[L[:, 1:]].any()
    keys, teams, salary = p.short_name.to_numpy()[L], p.TeamAbbrev.to_numpy()[L], p.Salary.to_numpy()[L].sum(axis=1)
    assert all(len(set(row)) == 6 for row in keys) and all(len(set(row)) == 2 for row in teams)
    assert salary.min() >= 40_000 and salary.max() <= 50_000
    live = set(S.mean[S.mean > 0].index)
    assert set(keys.ravel()) <= live and "Dan.Delta" not in set(keys.ravel())
    scores = sd.score_lineups(S, L[:3])
    by_hand = S.sims[keys[0, 0]] * 1.5 + S.sims[list(keys[0, 1:])].sum(axis=1)
    assert np.allclose(scores[0], by_hand.to_numpy(), atol=1e-3)


def test_omega_over_one_slate_is_portfolio_omega_and_draft_takes_slates():
    rng = np.random.default_rng(1)
    profit = rng.normal(-1, 20, (5, 400))
    assert np.allclose(omega_over(profit, 1), 1 + profit.mean(axis=1) / np.maximum(-profit, 0).mean(axis=1))
    assert np.allclose(omega_over(profit, 1), portfolio_omega(profit))
    cand = rng.normal(100, 15, (50, 300)).astype(np.float32)
    field = rng.normal(100, 15, (40, 300)).astype(np.float32)
    payouts = pd.DataFrame({"min_place": [1, 2], "max_place": [1, 10], "cash": [100.0, 10.0]})
    chosen, profits = draft_contests(cand, [Contest(field, np.full(40, 5), payouts, 5.0, 3)], "omega", slates=20)
    assert len(chosen[0]) == 3 and profits[0].shape == (3, 300)


def test_optimize_builds_entries_with_held_out_profit(tmp_path):
    S = sd.load_slate(1, "HOU @ PIT", salary_file(), run_folder(tmp_path), "2026_13_HOU_PIT", pd.Series(dtype=float), [])
    payouts = pd.DataFrame({"min_place": [1, 2, 6], "max_place": [1, 5, 50], "cash": [500.0, 50.0, 8.0]})
    contests = [{"contest_id": 1, "name": "A", "entry_fee": 5.0, "size": 300, "entries": 3, "payouts": payouts},
                {"contest_id": 2, "name": "B", "entry_fee": 1.0, "size": 200, "entries": 2, "payouts": payouts}]
    plan = sd.optimize(S, contests, FieldModel.load(sd.FIELD_MODEL), 500, "omega", 5, 40_000, progress=lambda _: None)
    assert [len(L) for L in plan.chosen] == [3, 2] and [p.shape for p in plan.profit_test] == [(3, 100), (2, 100)]
    assert plan.worlds == 40 and plan.generator == "mvc-boot"
    keys = [tuple(sorted(sd.key_index(S, L)[i])) + (sd.key_index(S, L)[i][0],) for L in plan.chosen for i in range(len(L))]
    assert len(set(keys)) == 5                                                    # no lineup entered twice
    T = sd.lineup_table(S, plan.chosen[0])
    assert list(T.columns[:6]) == ["CPT", "FLEX1", "FLEX2", "FLEX3", "FLEX4", "FLEX5"]
    ids = sd.dk_ids(S, plan.chosen[0])
    assert all(len(set(row)) == 6 for row in ids)
    assert plan.field_own.cpt.sum() == pytest.approx(1.0) and plan.field_own.flex.sum() == pytest.approx(5.0)


def test_entries_file_is_read_and_filled_by_slot():
    text = ("Entry ID,Contest Name,Contest ID,Entry Fee,CPT,FLEX,FLEX,FLEX,FLEX,FLEX,,Instructions\n"
            "111,Showdown,555,$3.00,,,,,,,,1. Locate\n222,Showdown,555,$3.00,,,,,,,,2. Paste\n"
            ",,,,,,,,,,,Position,Name + ID\n")
    e = dk.read_entries(io.BytesIO(text.encode()))
    assert list(e.columns) == ["Entry ID", "Contest Name", "Contest ID", "Entry Fee", "CPT", "FLEX", "FLEX", "FLEX", "FLEX", "FLEX"]
    assert len(e) == 2 and dk.not_entries(io.BytesIO(text.encode())) is None
    filled = dk.fill_entries(e, {"555": [[1, 2, 3, 4, 5, 6]]}, {1: "Aaron Alpha", 6: "Steelers"})
    assert filled.iat[0, 4] == "Aaron Alpha (1)" and filled.iat[0, 9] == "Steelers (6)" and filled.iat[1, 4] == ""
    assert dk.not_entries(io.BytesIO(b"a,b\n1,2\n")) is not None


def test_worlds_keep_means_and_give_the_crowd_part_of_the_error(tmp_path):
    from nflsim.dfs.worlds import add_worlds
    S = sd.load_slate(1, "HOU @ PIT", salary_file(), run_folder(tmp_path, sims=400), "2026_13_HOU_PIT",
                      pd.Series({"Aar.Alpha": 22.0}), ["Test"], blend=0.5)
    W = add_worlds(S, k=40, seed=3, u_sd=0.0)
    assert len(W.crowd) == 40 and np.bincount(W.world).tolist() == [10] * 40
    live = S.mean[S.mean > 0].index
    assert np.allclose(W.sims[live].mean(), S.sims[live].mean(), rtol=0.03)        # antithetic pairs
    # in each world a player's points move by the same shift the crowd sees: world mean / overall mean - 1 = d / mean
    d = W.crowd["Car.Charlie"] - S.field_mean["Car.Charlie"]
    assert np.allclose(d[0::2].to_numpy(), -d[1::2].to_numpy()) and d.abs().max() > 0
    ratio = W.sims["Car.Charlie"].groupby(W.world).sum() / S.sims["Car.Charlie"].groupby(W.world).sum()
    assert np.allclose(ratio.to_numpy() - 1, d.to_numpy() / S.mean["Car.Charlie"], atol=1e-4)
    assert (W.crowd["Fre.Fox"] == 0).all() and (W.crowd["Dan.Delta"] == 0).all()
    train, test = sd.split(W)
    assert set(W.world[train]) == set(range(20)) and set(W.world[test]) == set(range(20, 40))


def test_aimed_lineups_are_diverse_and_beat_a_high_threshold_more_often(tmp_path):
    S = sd.load_slate(1, "HOU @ PIT", salary_file(), run_folder(tmp_path, sims=400), "2026_13_HOU_PIT", pd.Series(dtype=float), [])
    L = sd.enumerate_lineups(S, 40_000)
    W, M = sd.lineup_weights(S, L)
    points = S.sims.to_numpy(np.float64)
    T = np.quantile(points @ W.T, 0.999, axis=1)                                 # a top-0.1% score per simulation
    mu, Sigma, c = sd._moments(points, T)
    got = sd.aim(W, M, mu, Sigma, c, T, 6)
    assert len(got) == 6 and all((M[a] @ M[b]) <= 4 for i, a in enumerate(got) for b in got[:i])
    scores = points @ W.T
    beat = (scores > T[:, None]).mean(axis=0)
    assert beat[got[0]] >= beat[int(np.argmax(W @ mu))]                          # beats the mean-best lineup's chance
    C = sd.candidates(S, L, points, {"first": T}, 20, "mvc-boot", np.random.default_rng(0), progress=lambda _: None)
    assert len(C) == len(set(C)) and len(C) >= 10


def test_draft_never_enters_a_lineup_twice_and_caps_exposure():
    rng = np.random.default_rng(2)
    cand = rng.normal(100, 15, (4, 200)).astype(np.float32)
    field = rng.normal(100, 15, (30, 200)).astype(np.float32)
    payouts = pd.DataFrame({"min_place": [1], "max_place": [10], "cash": [20.0]})
    cs = [Contest(field, np.full(30, 3), payouts, 5.0, 3), Contest(field, np.full(30, 3), payouts, 5.0, 3)]
    chosen, _ = draft_contests(cand, cs, "cash")
    flat = [r for c in chosen for r in c]
    assert len(flat) == 4 and len(set(flat)) == 4                                 # 6 entries, 4 lineups: 2 left empty
    players = np.array([[0, 1], [0, 2], [3, 4], [5, 6]])
    chosen, _ = draft_contests(cand, [Contest(field, np.full(30, 3), payouts, 5.0, 4)], "cash", lineups=players,
                               max_exposure=0.25)
    assert sorted(chosen[0])[:1] in ([0], [1]) and not {0, 1} <= set(chosen[0])  # player 0 in at most one entry
