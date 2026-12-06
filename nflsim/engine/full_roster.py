"""Full rosters in the simulator: every eligible player can be targeted or carry the ball, and players leave games.

On by default, reading nflsim/config/full_roster: target_pick.json/.pt and rusher_pick.json/.pt
(nflsim.models.candidate_pick) and exits.json (nflsim.sim.exit_settings). NFLSIM_FULL_ROSTER names another folder, or
"off" for the 11-slot engine (fixed target and rusher slot models, no exits). Teams carry their extra active players
after the 11 slots (QB2, WR5, RB4, TE4, ...), the pick networks choose among the players still in the game, and after
each offensive snap regulars may exit (injury, benching, blowout) at the measured rates. When the quarterback exits,
the next quarterback on the roster takes over.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

FULL_ROSTER_ENV = "NFLSIM_FULL_ROSTER"
QB_SWAP_ENV = "NFLSIM_QB_SWAP"
DEFAULT_FOLDER = Path(__file__).resolve().parents[1] / "config" / "full_roster"
FULL_LIMITS = {"QB": 3, "WR": 7, "RB": 5, "TE": 5}
BASE_LIMITS = {"QB": 1, "WR": 4, "RB": 3, "TE": 3}
POSITIONS = ["QB", "RB", "WR", "TE"]
USAGE = ("rush_rate", "deep", "medium", "short")
_SETTINGS: Dict[str, "FullRoster"] = {}


def slot_parts(position: str) -> tuple[str, int]:
    """("WR", 5) from "WR5"; ("K", 0) for unranked labels."""
    match = re.fullmatch(r"([A-Z]+)(\d+)", str(position))
    return (match.group(1), int(match.group(2))) if match else (str(position), 0)


def qb_swap_enabled() -> bool:
    """A backup QB's lineup values replace the starter's when he enters (on; NFLSIM_QB_SWAP=off to keep them)."""
    return os.environ.get(QB_SWAP_ENV, "").strip().lower() not in {"off", "0", "none", "false"}


def enabled() -> bool:
    return os.environ.get(FULL_ROSTER_ENV, "").strip().lower() not in {"off", "0", "none", "false"}


def settings() -> Optional["FullRoster"]:
    if not enabled():
        return None
    path = os.environ.get(FULL_ROSTER_ENV, "").strip() or str(DEFAULT_FOLDER)
    if path not in _SETTINGS:
        _SETTINGS[path] = FullRoster(Path(path))
    return _SETTINGS[path]


class PickNetwork:
    """The candidate scorer in numpy; the player half of the first layer is computed once per team-game."""

    def __init__(self, spec: dict, state: dict):
        self.spec = spec
        self.features = spec["features"]
        self.context = spec["context"]
        self.fill = spec.get("fill", {})
        scaling = spec["scaling"]
        self.x_mean, self.x_scale = np.asarray(scaling["x_mean"]), np.asarray(scaling["x_scale"])
        self.c_mean, self.c_scale = np.asarray(scaling["c_mean"]), np.asarray(scaling["c_scale"])
        w1 = state["0.weight"]
        n = len(self.features)
        self.w_player, self.w_context, self.b1 = w1[:, :n], w1[:, n:], state["0.bias"]
        self.w2, self.b2, self.w3, self.b3 = state["2.weight"], state["2.bias"], state["4.weight"], state["4.bias"]

    def player_rows(self, players: list, columns: List[str]) -> np.ndarray:
        """Training's candidate features (nflsim.models.candidate_pick.candidates) for one team's candidates."""
        raw = {}
        for column in columns:
            values = np.array([_number(player.value(column, np.nan)) for player in players])
            raw[f"{column}_missing"] = np.isnan(values).astype(float)
            raw[column] = np.where(np.isnan(values), self.fill.get(column, 0.0), values)
        parts = [slot_parts(player.position) for player in players]
        raw["depth"] = np.clip([_number(player.value("depth_team", np.nan), rank) for player, (_, rank) in zip(players, parts)], 1, 5)
        raw["rank"] = np.clip([rank for _, rank in parts], 1, 6)
        raw["beyond_slots"] = np.array([float(rank > BASE_LIMITS.get(position, 0)) for position, rank in parts])
        for position in POSITIONS:
            raw[f"pos_{position}"] = np.array([float(p == position) for p, _ in parts])
        for column in [c for c in columns if c in USAGE]:
            total = raw[column].sum()
            raw[f"{column}_share"] = raw[column] / total if total > 0 else np.zeros(len(players))
        raw["team_size"] = np.full(len(players), float(len(players)))
        X = np.column_stack([raw[name] for name in self.features])
        return ((X - self.x_mean) / self.x_scale) @ self.w_player.T

    def scores(self, player_part: np.ndarray, context: List[float]) -> np.ndarray:
        c = (np.asarray(context, dtype=float) - self.c_mean) / self.c_scale
        hidden = np.maximum(player_part + (c @ self.w_context.T + self.b1)[None, :], 0.0)
        hidden = np.maximum(hidden @ self.w2.T + self.b2, 0.0)
        return (hidden @ self.w3.T + self.b3)[:, 0]


def _number(value, default=np.nan) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if np.isfinite(number) else float(default)


class FullRoster:
    def __init__(self, folder: Path):
        import torch
        self.networks = {}
        for model in ("target", "rusher"):
            spec = json.loads((folder / f"{model}_pick.json").read_text())
            state = {key: value.numpy().astype(float) for key, value in torch.load(folder / f"{model}_pick_model.pt", map_location="cpu", weights_only=True).items()}
            self.networks[model] = PickNetwork(spec, state)
        self.exits = json.loads((folder / "exits.json").read_text())

    # Candidates and picks
    def candidates(self, team, model: str) -> list:
        gone = getattr(team, "exited", set())
        qb = current_qb(team)
        players = []
        for player in team.players:
            position, rank = slot_parts(player.position)
            if position not in POSITIONS or player.player_id in gone:
                continue
            if position == "QB" and (model == "target" or player is not qb):
                continue  # targets skip quarterbacks; only the quarterback in the game can carry
            players.append(player)
        return players

    def pick(self, team, model: str, context: List[float]):
        network = self.networks[model]
        cache = team.__dict__.setdefault("_pick_cache", {})
        players = self.candidates(team, model)
        key = (model, tuple(id(player) for player in players))
        if key not in cache:
            columns = [c for c in network.features if not c.endswith(("_missing", "_share")) and c not in
                       {"depth", "rank", "beyond_slots", "team_size", *[f"pos_{p}" for p in POSITIONS]}]
            cache[key] = network.player_rows(players, columns)
        scores = network.scores(cache[key], context)
        sd = float(network.spec.get("game_effect_sd", 0.0))
        if sd > 0:
            # One draw per player per game (candidate_pick sigma): a player's share moves with the game plan.
            effects = team.__dict__.setdefault("_pick_effects", {})
            if (model, players[0].player_id) not in effects:
                # Drawn for the whole team from a side generator seeded off the game's stream without advancing it, so
                # builds with and without effects keep the same draws for everything else (NFLSIM_PAIRED_SEEDS).
                _, keys, position = np.random.get_state()[:3]
                side = np.random.default_rng([int(keys[position % len(keys)]), int(position), len(model)])
                for player in team.players:
                    effects.setdefault((model, player.player_id), sd * side.standard_normal())
            scores = scores + np.array([effects[(model, player.player_id)] for player in players])
        weights = np.exp(scores - scores.max())
        return players[int(np.random.choice(len(players), p=weights / weights.sum()))]

    # Exits
    def draw_exits(self, team, quarter: int, margin: float) -> None:
        rates = self.exits["rates"]
        bucket = _margin_bucket(margin, self.exits["margin_edges"], self.exits["margins"])
        quarter = str(min(max(int(quarter), 1), 4))
        gone = team.__dict__.setdefault("exited", set())
        qbs = [player for player in team.players if slot_parts(player.position)[0] == "QB"]
        for player in team.players:
            position, rank = slot_parts(player.position)
            if position not in rates or player.player_id in gone:
                continue
            if position == "QB":
                if player is not current_qb(team) or len(qbs) - len(gone & {p.player_id for p in qbs}) < 2:
                    continue  # only the quarterback in the game leaves, and only when someone can replace him
            elif rank > self.exits["regular_ranks"].get(position, 0):
                continue
            if np.random.random() < rates[position][quarter][bucket]:
                gone.add(player.player_id)


def _margin_bucket(margin: float, edges, names) -> str:
    for upper, name in zip(edges[1:], names):
        if margin <= upper:
            return name
    return names[-1]


def current_qb(team):
    """The quarterback in the game: the best-ranked one who has not exited (QB1 when nobody has)."""
    gone = getattr(team, "exited", set())
    qbs = sorted((player for player in team.players if slot_parts(player.position)[0] == "QB"),
                 key=lambda player: slot_parts(player.position)[1])
    for player in qbs:
        if player.player_id not in gone:
            return player
    return qbs[0] if qbs else None
