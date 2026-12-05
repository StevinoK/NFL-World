"""In-game exits from play-by-play participation: a regular who stops playing well before his team's last snap.

A player is a regular in a team-game when he was on the field for at least REGULAR_SHARE of his team's offensive snaps
between his first and last snap (and at least MIN_SNAPS snaps). He exited when his last snap came with at least
MIN_REMAINING team snaps still to play: injuries, benchings and starters pulled in blowouts. The simulator draws these
exits (nflsim.sim.exit_settings) and the candidate pick models (nflsim.models.candidate_pick) are trained without
a player after his exit, so the two do not count the same absence twice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REGULAR_SHARE = 0.4
MIN_SNAPS = 5
MIN_REMAINING = 8
SKILL = ("QB", "RB", "WR", "TE")


def snap_order(pbp: pd.DataFrame) -> pd.DataFrame:
    """Offensive snaps (pass and run plays with participation) numbered within each team-game."""
    plays = pbp[pbp.play_type.isin(["pass", "run"]) & pbp.offense_players.notna()]
    plays = plays.sort_values(["game_id", "play_id"]).copy()
    plays["snap"] = plays.groupby(["game_id", "posteam"]).cumcount()
    plays["snaps"] = plays.groupby(["game_id", "posteam"]).snap.transform("max") + 1
    return plays


def player_games(plays: pd.DataFrame, roster: pd.DataFrame) -> pd.DataFrame:
    """One row per skill player-game: first and last snap, snaps, regular and exit flags."""
    positions = roster[["game_id", "player_id", "position"]].copy()
    positions["position"] = positions.position.replace({"FB": "RB"})
    positions = positions[positions.position.isin(SKILL)].drop_duplicates(["game_id", "player_id"])
    long = plays.assign(player_id=plays.offense_players.str.split(";")).explode("player_id")
    long = long[["game_id", "posteam", "snap", "snaps", "player_id"]].merge(positions, on=["game_id", "player_id"], how="inner")
    games = long.groupby(["game_id", "posteam", "player_id", "position"]).agg(
        first=("snap", "min"), last=("snap", "max"), played=("snap", "size"), snaps=("snaps", "first")).reset_index()
    span = games["last"] - games["first"] + 1
    games["regular"] = (games.played / span >= REGULAR_SHARE) & (games.played >= MIN_SNAPS)
    games["exit"] = games.regular & (games.snaps - 1 - games["last"] >= MIN_REMAINING)
    games["exit_snap"] = np.where(games.exit, games["last"], np.inf)
    return games


def exit_snaps(pbp: pd.DataFrame, roster: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(play_id -> snap number per game, player-game exits with exit_snap)."""
    plays = snap_order(pbp)
    games = player_games(plays, roster)
    return plays[["game_id", "play_id", "posteam", "snap"]], games[games.exit][["game_id", "posteam", "player_id", "position", "exit_snap"]]
