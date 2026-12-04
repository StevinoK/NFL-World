"""Data preparation for the top-down prototype: team-game and player-game tables from nflverse files.

Reads the nflverse release files directly (no nfl_data_py), from one folder:

    pbp_<season>.parquet      play_by_play_<season>.parquet from the pbp release
    roster_<season>.parquet   roster_weekly_<season>.parquet from the weekly_rosters release
    inj_<season>.parquet      injuries_<season>.parquet from the injuries release
    games.csv                 nflverse/nfldata data/games.csv

Stat definitions match nflsim.sim.joint_outcomes.actual_player_stats, so team totals equal the sum of what
that scorer counts for players: regular season only, two-point tries dropped, a pass attempt is a dropback
that is not a sack, rushing counts every rush_attempt (scrambles included).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TEAM_ALIASES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
SKILL = {"QB", "RB", "FB", "WR", "TE"}
PBP_COLUMNS = ["game_id", "season", "week", "season_type", "posteam", "defteam", "home_team", "away_team",
               "pass_attempt", "sack", "rush_attempt", "two_point_attempt", "passing_yards", "rushing_yards",
               "receiving_yards", "complete_pass", "pass_touchdown", "rush_touchdown", "interception",
               "passer_player_id", "rusher_player_id", "receiver_player_id", "epa", "success"]
TEAM_STATS = ["pass_att", "completions", "pass_yds", "pass_td", "ints", "sacks", "targets", "rush_att", "rush_yds",
              "rush_td", "points"]
PLAYER_STATS = ["targets", "receptions", "rec_yds", "rec_td", "carries", "rush_yds", "rush_td", "dropbacks"]


def team(code):
    return TEAM_ALIASES.get(code, code)


def load_pbp(data_dir: Path, seasons) -> pd.DataFrame:
    frames = [pd.read_parquet(Path(data_dir) / f"pbp_{season}.parquet", columns=PBP_COLUMNS) for season in seasons]
    return pd.concat(frames, ignore_index=True)


def plays(pbp: pd.DataFrame) -> pd.DataFrame:
    rows = pbp[pbp.season_type.eq("REG") & pbp.two_point_attempt.ne(1) & pbp.posteam.notna()].copy()
    dropback = rows.pass_attempt.eq(1)
    sack = rows.sack.eq(1)
    attempt = dropback & ~sack
    rush = rows.rush_attempt.eq(1) & rows.rusher_player_id.notna()
    rows["att"] = attempt.astype(float)
    rows["sk"] = (dropback & sack).astype(float)
    rows["cmp"] = (attempt & rows.complete_pass.eq(1)).astype(float)
    rows["pyds"] = rows.passing_yards.fillna(0.0).where(dropback & rows.passer_player_id.notna(), 0.0)
    rows["ptd"] = (dropback & rows.pass_touchdown.eq(1)).astype(float)
    rows["int"] = (dropback & rows.interception.eq(1)).astype(float)
    rows["tgt"] = (attempt & rows.receiver_player_id.notna()).astype(float)
    rows["ratt"] = rush.astype(float)
    rows["ryds"] = rows.rushing_yards.fillna(0.0).where(rush, 0.0)
    rows["rtd"] = (rush & rows.rush_touchdown.eq(1)).astype(float)
    rows["recyds"] = rows.receiving_yards.fillna(0.0).where(attempt, 0.0)
    rows["dropback"] = (dropback & rows.passer_player_id.notna()).astype(float)
    scrimmage = (dropback | rush) & rows.epa.notna()
    rows["snap"] = scrimmage.astype(float)
    rows["epa_play"] = rows.epa.fillna(0.0).where(scrimmage, 0.0)
    rows["success_play"] = rows.success.fillna(0.0).where(scrimmage, 0.0)
    rows["pass_epa"] = rows.epa.fillna(0.0).where(scrimmage & dropback, 0.0)
    for column in ("posteam", "defteam", "home_team", "away_team"):
        rows[column] = rows[column].map(team)
    return rows


def schedule(data_dir: Path, seasons) -> pd.DataFrame:
    games = pd.read_csv(Path(data_dir) / "games.csv")
    games = games[games.season.isin(list(seasons)) & games.game_type.eq("REG")].copy()
    for column in ("home_team", "away_team"):
        games[column] = games[column].map(team)
    return games


def team_games(rows: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, offense): the TEAM_STATS, the starter's share of dropbacks, and game keys."""
    totals = rows.groupby(["game_id", "posteam"]).agg(
        pass_att=("att", "sum"), completions=("cmp", "sum"), pass_yds=("pyds", "sum"), pass_td=("ptd", "sum"),
        ints=("int", "sum"), sacks=("sk", "sum"), targets=("tgt", "sum"), rush_att=("ratt", "sum"),
        rush_yds=("ryds", "sum"), rush_td=("rtd", "sum"), dropbacks=("dropback", "sum"),
        plays=("snap", "sum"), epa=("epa_play", "sum"), successes=("success_play", "sum"), pass_epa=("pass_epa", "sum")).reset_index()
    totals = totals.rename(columns={"posteam": "team"})
    played = games.dropna(subset=["home_score"])
    sides = pd.concat([
        played.assign(team=played.home_team, opp=played.away_team, home=1, points=played.home_score, qb1=played.home_qb_id),
        played.assign(team=played.away_team, opp=played.home_team, home=0, points=played.away_score, qb1=played.away_qb_id),
    ])[["game_id", "season", "week", "gameday", "team", "opp", "home", "points", "qb1"]]
    frame = sides.merge(totals, on=["game_id", "team"], how="inner")
    starter = rows[rows.dropback.eq(1)].groupby(["game_id", "posteam", "passer_player_id"]).size().rename("qb_dropbacks").reset_index()
    starter = starter.rename(columns={"posteam": "team", "passer_player_id": "qb1"})
    frame = frame.merge(starter, on=["game_id", "team", "qb1"], how="left")
    frame["qb1_share"] = (frame.qb_dropbacks.fillna(0.0) / frame.dropbacks.where(frame.dropbacks > 0)).fillna(1.0).clip(0, 1)
    return frame.drop(columns=["qb_dropbacks"]).sort_values(["season", "week", "game_id", "home"]).reset_index(drop=True)


def rosters(data_dir: Path, seasons, games: pd.DataFrame) -> pd.DataFrame:
    """Skill-position players on each team-game's weekly roster, with active status and injury-report status."""
    frames = []
    for season in seasons:
        roster = pd.read_parquet(Path(data_dir) / f"roster_{season}.parquet",
                                 columns=["season", "week", "team", "position", "status", "gsis_id", "full_name", "game_type"])
        frames.append(roster)
    roster = pd.concat(frames, ignore_index=True)
    roster = roster[roster.game_type.eq("REG") & roster.position.isin(SKILL) & roster.gsis_id.notna()].copy()
    roster["team"] = roster.team.map(team)
    roster["position"] = roster.position.replace({"FB": "RB"})
    injuries = []
    for season in seasons:
        path = Path(data_dir) / f"inj_{season}.parquet"
        if path.exists():
            injuries.append(pd.read_parquet(path, columns=["season", "week", "team", "gsis_id", "report_status", "game_type"]))
    if injuries:
        injury = pd.concat(injuries, ignore_index=True)
        injury = injury[injury.game_type.eq("REG")].drop(columns="game_type")
        injury["team"] = injury.team.map(team)
        roster = roster.merge(injury.drop_duplicates(["season", "week", "team", "gsis_id"]), on=["season", "week", "team", "gsis_id"], how="left")
    else:
        roster["report_status"] = np.nan
    sides = pd.concat([games.assign(team=games.home_team), games.assign(team=games.away_team)])[["game_id", "season", "week", "team"]]
    roster = roster.merge(sides, on=["season", "week", "team"], how="inner")
    return roster.drop_duplicates(["game_id", "team", "gsis_id"]).rename(columns={"gsis_id": "player_id"})


def player_games(rows: pd.DataFrame, roster: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, team, player) for every active skill player and every player with a play, with
    their stats, the team's targets and rushes, and the position."""
    def by(column, values):
        frame = rows[rows[column].notna()].groupby(["game_id", "posteam", column]).agg(**values).reset_index()
        return frame.rename(columns={"posteam": "team", column: "player_id"}).set_index(["game_id", "team", "player_id"])
    receiving = by("receiver_player_id", {"targets": ("tgt", "sum"), "receptions": ("cmp", "sum"), "rec_yds": ("recyds", "sum"), "rec_td": ("ptd", "sum")})
    receiving = receiving[receiving.targets > 0]
    rushing = by("rusher_player_id", {"carries": ("ratt", "sum"), "rush_yds": ("ryds", "sum"), "rush_td": ("rtd", "sum")})
    rushing = rushing[rushing.carries > 0]
    passing = by("passer_player_id", {"dropbacks": ("dropback", "sum")})
    stats = pd.concat([receiving, rushing, passing], axis=1).fillna(0.0).reset_index()
    active = roster[roster.status.eq("ACT")][["game_id", "team", "player_id", "position"]]
    frame = active.merge(stats, on=["game_id", "team", "player_id"], how="outer")
    positions = roster.drop_duplicates("player_id").set_index("player_id").position
    frame["position"] = frame.position.fillna(frame.player_id.map(positions)).fillna("WR")
    frame[PLAYER_STATS] = frame[PLAYER_STATS].fillna(0.0)
    keys = teams[["game_id", "team", "season", "week", "targets", "rush_att", "dropbacks"]].rename(
        columns={"targets": "team_targets", "rush_att": "team_carries", "dropbacks": "team_dropbacks"})
    frame = frame.merge(keys, on=["game_id", "team"], how="inner")
    return frame.sort_values(["season", "week", "game_id", "team", "player_id"]).reset_index(drop=True)
