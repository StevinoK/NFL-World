"""Hybrid: another simulator's team totals with this prototype's player allocation.

Reads any run folder in the joint_outcomes layout (for example a play-engine backtest run), rebuilds each
simulated team-game's totals from its player rows (pass attempts, completions, passing yards, pass TDs, INTs,
sacks, rush attempts, rush yards and rush TDs, QB1's share of attempts) and its score, and re-splits them to
this prototype's slots with its Dirichlet-multinomial shares. Points, team totals and game script stay exactly
as the source simulated them; only who gets the targets, carries, catches, yards and TDs changes.

Scoring the source, the prototype and the hybrid on the same games shows which layer each one does better.

The source must list every passer (engine runs do; prototype runs list a backup's passing on the untracked row).

    python reallocate.py --data <parquet dir> --season 2026 --source <run dir> --output <run dir> [--allocation slot]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import calibrate as cal
import data as d
import estimates as e
import sim

PASS_STATS = {"pass_attempts": "pass_att", "completions": "completions", "passing_yards": "pass_yds",
              "passing_touchdowns": "pass_td", "interceptions": "ints", "sacks": "sacks"}
RUSH_STATS = {"rushing_attempts": "rush_att", "rushing_yards": "rush_yds", "rushing_touchdowns": "rush_td"}


def prepare(data_dir, season, allocation, first_history=2017):
    seasons = range(first_history - 1, season + 1)
    rows = d.plays(d.load_pbp(data_dir, seasons))
    schedule = d.schedule(data_dir, seasons)
    teams = d.team_games(rows, schedule).sort_values(["season", "week", "game_id", "home"]).reset_index(drop=True)
    roster = d.rosters(data_dir, seasons, schedule)
    players = d.player_games(rows, roster, teams)
    train = list(range(first_history, season))
    roles = e.player_roles(players, players.season.isin(train))
    fit_teams = teams[teams.season.isin(train[-3:])]
    fit_slots = sim.slots(roster, roles, fit_teams)
    constants = sim.fit_constants(rows, teams, players, fit_slots, train[-3:])
    if allocation == "slot":
        tagged = cal.tagged_slots(fit_slots, players, teams, constants["other_targets"], constants["other_carries"])
        constants["slot_alpha"] = cal.slot_concentrations(tagged)
        constants["gamma_rec"], _ = cal.yards_shape(tagged, "rec", ["WR1", "WR2", "TE1", "RB1"])
        constants["gamma_carry"], _ = cal.yards_shape(tagged, "carry", ["RB1", "QB1"])
    history = teams[teams.season.isin(train[-3:])]
    constants["targets_per_attempt"] = float(history.targets.sum() / history.pass_att.sum())
    return teams, roster, roles, constants


def source_totals(players, scores):
    """Per (game, team, simulation) team totals and QB1 share from a run's player rows and score rows."""
    offense = players[players.position.str.match(r"^(QB|RB|WR|TE)\d$", na=False)]
    totals = offense.groupby(["game_id", "team", "simulation"])[[*PASS_STATS, *RUSH_STATS]].sum()
    qb1 = offense[offense.position.eq("QB1")].groupby(["game_id", "team", "simulation"]).pass_attempts.sum()
    totals["qb1_share"] = (qb1.reindex(totals.index).fillna(0) / totals.pass_attempts.where(totals.pass_attempts > 0)).fillna(1.0).clip(0, 1)
    points = pd.concat([scores[["game_id", "simulation", "home_team", "home"]].set_axis(["game_id", "simulation", "team", "points"], axis=1),
                        scores[["game_id", "simulation", "away_team", "away"]].set_axis(["game_id", "simulation", "team", "points"], axis=1)])
    return totals.reset_index().merge(points, on=["game_id", "team", "simulation"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allocation", choices=["pooled", "slot"], default="slot")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    teams, roster, roles, constants = prepare(args.data, args.season, args.allocation)
    rng = np.random.default_rng(args.seed)
    raw = args.output / "raw_games"
    raw.mkdir(parents=True, exist_ok=True)
    for path in sorted((args.source / "raw_games").glob("*_players.csv")):
        source_players = pd.read_csv(path, usecols=lambda c: c in {"game_id", "team", "simulation", "position", *PASS_STATS, *RUSH_STATS})
        scores = pd.read_csv(path.with_name(path.name.replace("_players", "")))
        totals = source_totals(source_players, scores)
        game_teams = teams[teams.game_id.isin(totals.game_id.unique())]
        game_slots = sim.slots(roster, roles, game_teams)
        frames = []
        for (game_id, team), block in totals.groupby(["game_id", "team"]):
            block = block.sort_values("simulation")
            team_slots = game_slots[(game_slots.game_id == game_id) & (game_slots.team == team)]
            if team_slots.empty:
                continue
            t = {stat: block[column].to_numpy(float) for column, stat in {**PASS_STATS, **RUSH_STATS}.items()}
            t["targets"] = np.minimum(rng.binomial(t["pass_att"].astype(np.int64), constants["targets_per_attempt"]), t["pass_att"])
            t["completions"] = np.minimum(t["completions"], t["targets"])
            t["pass_td"] = np.minimum(t["pass_td"], t["completions"])
            stats = sim.simulate_team(t, block.qb1_share.to_numpy(float), team_slots, constants, rng)
            for slot, values in stats.items():
                frame = pd.DataFrame({k: v for k, v in values.items() if k != "player_id"})
                frame.insert(0, "player_id", values["player_id"])
                frame.insert(0, "position", slot)
                frame.insert(0, "simulation", block.simulation.to_numpy())
                frame.insert(0, "team", team)
                frame.insert(0, "game_id", game_id)
                frames.append(frame)
            # The source's own QB1 passing line is kept (only its receivers and rushers are re-split).
            qb_rows = frames[-len(stats):]
            for frame in qb_rows:
                if frame.position.iat[0] == "QB1":
                    source_qb = source_players[(source_players.game_id == game_id) & (source_players.team == team) & source_players.position.eq("QB1")]
                    source_qb = source_qb.groupby("simulation")[list(PASS_STATS)].sum().reindex(block.simulation).fillna(0.0)
                    for column in PASS_STATS:
                        frame[column] = source_qb[column].to_numpy()
        pd.concat(frames, ignore_index=True).round(2).to_csv(raw / path.name, index=False)
        scores.to_csv(raw / path.name.replace("_players", ""), index=False)
    for name in ("backtest_2025_results.csv",):
        pd.read_csv(args.source / name).to_csv(args.output / name, index=False)
    (args.output / "constants.json").write_text(json.dumps({"season": args.season, "source": str(args.source), "allocation": args.allocation,
                                                             **{k: v for k, v in constants.items() if not k.endswith("loglik")}}, indent=1))


if __name__ == "__main__":
    main()
