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
