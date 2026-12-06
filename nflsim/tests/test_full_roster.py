import json

import numpy as np
import pandas as pd
import pytest
import torch

from nflsim.engine import full_roster
from nflsim.engine.simulation_runtime import Player
from nflsim.models.candidate_pick import RECEIVER, RUSHER, CandidateScorer, feature_names


def player(position, player_id=None, **values):
    attributes = {column: values.get(column, 0.1) for column in {*RECEIVER, *RUSHER}}
    attributes["depth_team"] = values.get("depth_team", float(position[-1]))
    return Player(player_id or position, position, player_id or position, pd.DataFrame([attributes]))


class Team:
    def __init__(self, players):
        self.players = players


def write_folder(tmp_path, rates=None):
    for model, context in (("target", 6), ("rusher", 5)):
        names = feature_names(model)
        scorer = CandidateScorer(len(names), context, hidden=4)
        torch.save(scorer.net.state_dict(), tmp_path / f"{model}_pick_model.pt")
        spec = {"features": names, "context": ["c"] * context, "fill": {},
                "scaling": {"x_mean": [0.0] * len(names), "x_scale": [1.0] * len(names), "c_mean": [0.0] * context, "c_scale": [1.0] * context}}
        (tmp_path / f"{model}_pick.json").write_text(json.dumps(spec))
    rate = {str(q): {m: (rates or 0.0) for m in ["trail17", "trail9", "close", "lead9", "lead17"]} for q in range(1, 5)}
    exits = {"margin_edges": [-99, -17, -9, 8, 16, 99], "margins": ["trail17", "trail9", "close", "lead9", "lead17"],
             "regular_ranks": {"QB": 1, "RB": 2, "WR": 3, "TE": 1}, "rates": {p: rate for p in ["QB", "RB", "WR", "TE"]}}
    (tmp_path / "exits.json").write_text(json.dumps(exits))
    return full_roster.FullRoster(tmp_path)


def roster():
    return Team([player(p) for p in ["QB1", "QB2", "WR1", "WR2", "WR5", "RB1", "RB4", "TE1", "K1"]])


def test_candidates_skip_quarterbacks_for_targets_and_backups_for_carries(tmp_path):
    settings, team = write_folder(tmp_path), roster()
    assert [p.position for p in settings.candidates(team, "target")] == ["WR1", "WR2", "WR5", "RB1", "RB4", "TE1"]
    assert [p.position for p in settings.candidates(team, "rusher")] == ["QB1", "WR1", "WR2", "WR5", "RB1", "RB4", "TE1"]
    team.exited = {"QB1", "WR1"}
    assert full_roster.current_qb(team).position == "QB2"
    assert [p.position for p in settings.candidates(team, "rusher")] == ["QB2", "WR2", "WR5", "RB1", "RB4", "TE1"]


def test_picks_are_drawn_from_candidates_and_extras_can_be_picked(tmp_path):
    settings, team = write_folder(tmp_path), roster()
    np.random.seed(0)
    picked = {settings.pick(team, "target", [8, 1, 10, 50, 0, 1800]).position for _ in range(400)}
    assert picked <= {"WR1", "WR2", "WR5", "RB1", "RB4", "TE1"} and "WR5" in picked


def test_exits_only_for_regulars_and_quarterbacks_with_a_backup(tmp_path):
    settings = write_folder(tmp_path, rates=1.0)
    team = roster()
    settings.draw_exits(team, 2, 0.0)
    # Every regular leaves at rate 1; WR5, RB4 and the kicker are not regulars; QB2 has nobody behind him.
    assert team.exited == {"QB1", "WR1", "WR2", "RB1", "TE1"}
    settings.draw_exits(team, 3, -20.0)
    assert full_roster.current_qb(team).position == "QB2" and "QB2" not in team.exited


def test_slot_parts_on_by_default_and_off_switch(monkeypatch):
    assert full_roster.slot_parts("WR5") == ("WR", 5) and full_roster.slot_parts("K") == ("K", 0)
    monkeypatch.delenv(full_roster.FULL_ROSTER_ENV, raising=False)
    assert full_roster.enabled() and full_roster.settings() is not None  # the shipped nflsim/config/full_roster
    monkeypatch.setenv(full_roster.FULL_ROSTER_ENV, "off")
    assert full_roster.settings() is None and not full_roster.enabled()


def test_game_effects_are_drawn_once_per_player_per_game(tmp_path):
    settings = write_folder(tmp_path)
    spec = json.loads((tmp_path / "target_pick.json").read_text())
    settings.networks["target"].spec["game_effect_sd"] = 0.5
    team = roster()
    np.random.seed(1)
    before = np.random.get_state()
    team._pick_effects = {}
    settings.pick(team, "target", [8, 1, 10, 50, 0, 1800])
    first = dict(team._pick_effects)
    assert len(first) == 9 and all(key[0] == "target" for key in first) and np.std(list(first.values())) > 0
    settings.pick(team, "target", [8, 1, 10, 50, 0, 1800])
    assert team._pick_effects == first and "game_effect_sd" not in spec
    # The effects leave the game's stream alone: the same picks come out with effects of zero size.
    def next_draw(sd):
        np.random.set_state(before)
        team._pick_effects = {}
        settings.networks["target"].spec["game_effect_sd"] = sd
        for _ in range(3):
            settings.pick(team, "target", [8, 1, 10, 50, 0, 1800])
        return np.random.random()
    assert next_draw(0.5) == next_draw(0.0)
    assert team._pick_effects == {}  # no effects drawn at size zero


class _Side:
    def __init__(self, home, attributes, players):
        self.home, self.attributes, self.players = home, attributes, players


class _Stub:
    pass


def test_swap_quarterback_applies_backup_values_and_restores_the_starter():
    from nflsim.sim.runtime import RidgeGame
    qb1 = player("QB1")
    qb2 = player("QB2", "b2")
    qb2.attributes["qbswap|pv|pv_off_qb"] = -1.5
    qb2.attributes["qbswap|epa_rate|subject"] = -0.1
    wr = player("WR1")
    wr.attributes["epa_rate"] = 0.2
    home = _Side("home", pd.Series({"pv_off_qb": 2.0, "epa_rate": 0.1, "opp_pass_epa_rate": 0.0}), [qb1, qb2, wr])
    away = _Side("away", pd.Series({"pv_off_qb": 0.5, "epa_rate": 0.0, "opp_pass_epa_rate": 0.1}), [player("QB1", "a1")])
    game, runtime = _Stub(), _Stub()
    runtime.opponent_context, runtime.game_effects = {}, None
    game.team1, game.team2, game.runtime = away, home, runtime
    game._raw_attributes, game._qb_baseline = {id(away): away.attributes, id(home): home.attributes}, {}
    game._set_context = lambda first, second, rt: RidgeGame._set_context(game, first, second, rt)
    RidgeGame.swap_quarterback(game, home, qb2)
    assert home.attributes["pv_off_qb"] == -1.5 and home.attributes["epa_rate"] == pytest.approx(0.0)
    assert wr.attributes["epa_rate"].iloc[0] == pytest.approx(0.1) and away.attributes["opp_pass_epa_rate"] == pytest.approx(0.0)
    assert runtime.team_context["home"]["pv_off_qb"] == -1.5
    RidgeGame.swap_quarterback(game, home, qb1)  # back to the starter: pregame rows
    assert home.attributes["pv_off_qb"] == 2.0 and wr.attributes["epa_rate"].iloc[0] == pytest.approx(0.2)
    assert away.attributes["opp_pass_epa_rate"] == pytest.approx(0.1)
