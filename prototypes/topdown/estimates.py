"""Pregame estimates, using only games strictly before each game's week.

Team means: for each stat, mean = league * offense factor * opponent defense factor * home factor. Each factor is a
shrunk, exponentially weighted ratio of the team's past games to the league mean (k pseudo-games at 1.0). There is
no opponent adjustment and no ridge: the point is to see how far a crude mean gets with a good joint layer.

Player roles: exponentially weighted target share, carry share and dropback share over the player's past active
games (any team), shrunk to the position's average, plus shrunk catch rate, yards per reception, yards per carry
and touchdown rates. Role (shares) and efficiency (rates) are kept apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import TEAM_STATS

TEAM_DECAY, TEAM_SEASON_DECAY = 0.9, 0.5      # per game, and again at a season boundary
TEAM_SHRINK = 16.0                             # pseudo-games at the league mean, chosen on 2018-22 RMSE
STRENGTH_SHRINK_PLAYS = 300.0                  # pseudo-plays at league-average EPA/success
PLAYER_DECAY, PLAYER_SEASON_DECAY = 0.85, 0.5
LEAGUE_WEEKS = 34                              # league means over about the last two seasons of weeks


def week_index(frame):
    return frame.season * 100 + frame.week


def ew_prior(frame, key, columns, decay, season_decay):
    """Exponentially weighted sums of `columns` over each key's strictly earlier rows (rows must be sorted by
    season and week within each key), and the weighted count as `_n`."""
    out = np.zeros((len(frame), len(columns) + 1))
    values = frame[columns].to_numpy(float)
    seasons = frame.season.to_numpy()
    for _, index in frame.groupby(key, sort=False).indices.items():
        sums = np.zeros(len(columns) + 1)
        last = None
        for position in index:
            if last is not None:
                factor = decay * (season_decay if seasons[position] != seasons[last] else 1.0)
                sums = factor * (sums + np.append(values[last], 1.0))
            out[position] = sums
            last = position
    return pd.DataFrame(out, columns=[*columns, "_n"], index=frame.index)


def league_means(teams, stats=TEAM_STATS):
    """For each (season, week), mean of each stat per team-game over the previous LEAGUE_WEEKS played weeks."""
    weekly = teams.groupby(["season", "week"])[stats].agg(["sum", "count"])
    keys = list(weekly.index)
    rows = []
    for position, key in enumerate(keys):
        window = weekly.iloc[max(0, position - LEAGUE_WEEKS):position]
        if window.empty:
            window = weekly.iloc[:1]
        rows.append({"season": key[0], "week": key[1], **{s: window[(s, "sum")].sum() / window[(s, "count")].sum() for s in stats}})
    return pd.DataFrame(rows)


def team_means(teams, shrink=None):
    """Pregame mean of every TEAM_STATS column for each team-game row (columns mu_<stat>)."""
    shrink = shrink or {}
    teams = teams.sort_values(["season", "week", "game_id", "home"]).reset_index(drop=True)
    league = teams[["season", "week"]].merge(league_means(teams), on=["season", "week"], how="left")
    # Each team's allowed stats are the opponent's offensive rows of the same game.
    allowed = teams[["game_id", "team", *TEAM_STATS]].rename(columns={"team": "opp"})
    allowed = teams[["game_id", "team", "season", "week"]].merge(allowed, left_on=["game_id", "team"], right_on=["game_id", "opp"], how="left").drop(columns="opp")
    # Use ratios to the league mean of the day so league drift does not leak into the factors.
    ratio_offense = teams[TEAM_STATS].to_numpy(float) / league[TEAM_STATS].to_numpy(float)
    ratio_allowed = allowed[TEAM_STATS].to_numpy(float) / league[TEAM_STATS].to_numpy(float)
    off = ew_prior(teams.assign(**dict(zip(TEAM_STATS, ratio_offense.T))), "team", TEAM_STATS, TEAM_DECAY, TEAM_SEASON_DECAY)
    dfn = ew_prior(teams.assign(**dict(zip(TEAM_STATS, ratio_allowed.T))), "team", TEAM_STATS, TEAM_DECAY, TEAM_SEASON_DECAY)
    home_ratio = home_factors(teams)
    by_game_team = {}
    for stat in TEAM_STATS:
        k = shrink.get(stat, TEAM_SHRINK)
        offense = (off[stat] + k) / (off["_n"] + k)
        defense = (dfn[stat] + k) / (dfn["_n"] + k)
        by_game_team[stat] = (offense, defense)
    out = teams.copy()
    opp_index = out.reset_index().set_index(["game_id", "team"])["index"]
    opponent_rows = opp_index.reindex(list(zip(out.game_id, out.opp))).to_numpy()
    for stat in TEAM_STATS:
        offense, defense = by_game_team[stat]
        home = np.where(out.home.eq(1), np.sqrt(home_ratio[stat]), 1 / np.sqrt(home_ratio[stat]))
        out[f"mu_{stat}"] = league[stat].to_numpy() * offense.to_numpy() * defense.to_numpy()[opponent_rows] * home
    out["games_before"] = off["_n"].to_numpy()
    return out


def home_factors(teams):
    home = teams[teams.home.eq(1)][TEAM_STATS].mean()
    away = teams[teams.home.eq(0)][TEAM_STATS].mean()
    return (home / away).to_dict()


# ---------------------------------------------------------------- players

RATES = {  # name: (numerator, denominator, pseudo-count in denominator units)
    "catch_rate": ("receptions", "targets", 40.0),
    "yards_per_rec": ("rec_yds", "receptions", 30.0),
    "td_per_target": ("rec_td", "targets", 80.0),
    "yards_per_carry": ("rush_yds", "carries", 60.0),
    "td_per_carry": ("rush_td", "carries", 80.0),
}
SHARES = {  # name: (numerator, team denominator, pseudo-games; 0.5 chosen on 2022-24 squared error)
    "target_share": ("targets", "team_targets", 0.5),
    "carry_share": ("carries", "team_carries", 0.5),
    "dropback_share": ("dropbacks", "team_dropbacks", 0.5),
}


def player_roles(players, train_mask):
    """Pregame role and efficiency for each player-game row. Priors are position means over `train_mask` rows."""
    players = players.sort_values(["season", "week", "game_id", "team", "player_id"]).reset_index(drop=True)
    train_mask = train_mask.reindex(players.index) if isinstance(train_mask, pd.Series) else train_mask
    columns = ["targets", "receptions", "rec_yds", "rec_td", "carries", "rush_yds", "rush_td", "dropbacks",
               "team_targets", "team_carries", "team_dropbacks"]
    sums = ew_prior(players, "player_id", columns, PLAYER_DECAY, PLAYER_SEASON_DECAY)
    train = players[train_mask]
    out = players.copy()
    for name, (num, den, k) in SHARES.items():
        prior = (train.groupby("position")[num].sum() / train.groupby("position")[den].sum()).reindex(players.position).fillna(0.0).to_numpy()
        avg_den = train[den].mean()
        out[name] = (sums[num] + k * avg_den * prior) / (sums[den] + k * avg_den)
    for name, (num, den, k) in RATES.items():
        prior = (train.groupby("position")[num].sum() / train.groupby("position")[den].sum()).reindex(players.position).to_numpy()
        prior = np.where(np.isfinite(prior), prior, train[num].sum() / train[den].sum())
        out[name] = (sums[num] + k * prior) / (sums[den] + k)
    out["games_before"] = sums["_n"].to_numpy()
    return out


# ---------------------------------------------------------------- team strength and the mean regression

STRENGTH = ["epa", "successes", "pass_epa"]
STRENGTH_DEN = {"epa": "plays", "successes": "plays", "pass_epa": "dropbacks"}


def strength(teams):
    """Shrunk, exponentially weighted per-play offense and defense-allowed rates: EPA/play, success rate and EPA
    per dropback. Defense columns are what each team allowed."""
    teams = teams.sort_values(["season", "week", "game_id", "home"]).reset_index(drop=True)
    columns = [*STRENGTH, "plays", "dropbacks"]
    allowed = teams[["game_id", "team", *columns]].rename(columns={"team": "opp"})
    allowed = teams[["game_id", "team", "season", "week"]].merge(allowed, left_on=["game_id", "team"], right_on=["game_id", "opp"], how="left").drop(columns="opp")
    off = ew_prior(teams, "team", columns, TEAM_DECAY, TEAM_SEASON_DECAY)
    dfn = ew_prior(allowed.assign(team=teams.team), "team", columns, TEAM_DECAY, TEAM_SEASON_DECAY)
    out = teams[["game_id", "team"]].copy()
    k = STRENGTH_SHRINK_PLAYS
    for name in STRENGTH:
        den = STRENGTH_DEN[name]
        league = teams[name].sum() / teams[den].sum()
        out[f"off_{name}"] = (off[name] + k * league) / (off[den] + k)
        out[f"def_{name}"] = (dfn[name] + k * league) / (dfn[den] + k)
    return out


def regression_means(teams, train_mask):
    """mu_<stat> from a linear regression of each stat on its ratio-model mean, both teams' offense and defense
    strength, and home, fit on `train_mask` rows only. Returns `teams` with mu_<stat> replaced."""
    base = team_means(teams)
    power = strength(teams)
    frame = base.merge(power, on=["game_id", "team"], how="left")
    opp = power.rename(columns={"team": "opp", **{c: f"opp_{c}" for c in power.columns if c not in ("game_id", "team")}})
    frame = frame.merge(opp, on=["game_id", "opp"], how="left")
    strength_columns = [c for c in frame.columns if c.startswith(("off_", "def_", "opp_off_", "opp_def_"))]
    train = train_mask.reindex(frame.index).fillna(False).to_numpy() if isinstance(train_mask, pd.Series) else np.asarray(train_mask)
    for stat in TEAM_STATS:
        X = np.column_stack([np.ones(len(frame)), frame[f"mu_{stat}"], frame.home, frame[strength_columns].to_numpy(float)])
        y = frame[stat].to_numpy(float)
        rows = train & np.isfinite(X).all(1)
        beta, *_ = np.linalg.lstsq(X[rows], y[rows], rcond=None)
        fitted = X @ beta
        floor = 0.05 * max(frame.loc[rows, stat].mean(), 0.1)
        frame[f"mu_{stat}"] = np.maximum(fitted, floor)
    return frame
