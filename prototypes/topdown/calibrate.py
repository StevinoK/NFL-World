"""Per-slot allocation noise, fit on training seasons only.

Share concentration. Given the team's actual total n and a player's pregame share p, a Dirichlet-multinomial
with concentration a gives the player's count a beta-binomial variance n p (1-p) (n+a)/(1+a). For each slot, a is
chosen so that this matches the mean squared error of the actual counts around n p in training team-games
(method of moments). One concentration for every player, fit by Dirichlet-multinomial likelihood, is dominated by
depth players with noisy shares and leaves the top slots too spread out.

Yards noise. Given actual receptions (carries) and actual team yards, the gamma shape for per-catch (per-carry)
yards is the one whose simulated split gives the top slots' yards a PIT dispersion of 1 on training team-games.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

TARGET_SLOTS = ["RB1", "RB2", "RB3", "WR1", "WR2", "WR3", "WR4", "TE1", "TE2", "TE3"]
CARRY_SLOTS = ["QB1", "RB1", "RB2", "RB3", "WR1", "WR2", "WR3", "WR4", "TE1", "TE2", "TE3"]
SHAPE_GRID = [0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0, 4.0, 5.5, 7.5]


def tagged_slots(slot_rows, players, teams, other_targets, other_carries):
    """Slot rows with actual counts, the team totals and normalized pregame shares (as the simulator uses them)."""
    actual = players[["game_id", "team", "player_id", "targets", "receptions", "rec_yds", "carries", "rush_yds"]]
    rows = slot_rows.merge(actual, on=["game_id", "team", "player_id"], how="left")
    rows[["targets", "receptions", "rec_yds", "carries", "rush_yds"]] = rows[["targets", "receptions", "rec_yds", "carries", "rush_yds"]].fillna(0.0)
    rows = rows.merge(teams[["game_id", "team", "targets", "rush_att", "completions", "pass_yds", "rush_yds"]].rename(
        columns={"targets": "team_targets", "rush_att": "team_carries", "completions": "team_completions",
                 "pass_yds": "team_pass_yds", "rush_yds": "team_rush_yds"}), on=["game_id", "team"])
    receivers = rows.position.ne("QB")
    t_share = rows.target_share.clip(1e-4, None).where(receivers, 0.0)
    rows["p_target"] = (1 - other_targets) * t_share / t_share.groupby([rows.game_id, rows.team]).transform("sum")
    c_share = rows.carry_share.clip(1e-4, None)
    rows["p_carry"] = (1 - other_carries) * c_share / c_share.groupby([rows.game_id, rows.team]).transform("sum")
    return rows


def concentration(x, n, p):
    """Method-of-moments beta-binomial concentration for one slot."""
    keep = (n > 1) & (p > 0)
    x, n, p = x[keep], n[keep], p[keep]
    observed = np.mean((x - n * p) ** 2)
    base = n * p * (1 - p)

    def gap(log_a):
        a = np.exp(log_a)
        return np.mean(base * (n + a) / (1 + a)) - observed
    lo, hi = np.log(0.3), np.log(5000.0)
    if gap(hi) >= 0:   # no more spread than multinomial
        return 5000.0
    if gap(lo) <= 0:
        return 0.3
    return float(np.exp(brentq(gap, lo, hi)))


def slot_concentrations(rows):
    out = {"targets": {}, "carries": {}}
    for slot in TARGET_SLOTS:
        part = rows[rows.slot.eq(slot)]
        if len(part) > 50:
            out["targets"][slot] = concentration(part.targets.to_numpy(float), part.team_targets.to_numpy(float), part.p_target.to_numpy(float))
    for slot in CARRY_SLOTS:
        part = rows[rows.slot.eq(slot)]
        if len(part) > 50:
            out["carries"][slot] = concentration(part.carries.to_numpy(float), part.team_carries.to_numpy(float), part.p_carry.to_numpy(float))
    return out


def yards_shape(rows, kind, slots_scored, sims=200, seed=0):
    """Gamma shape for per-event yards whose split of actual team yards over actual events calibrates the top
    slots' yards (12 var(PIT) = 1) on these team-games. Players outside the slots are one 'other' owner."""
    count, yards, team_yards, scale_column = (("receptions", "rec_yds", "team_pass_yds", "yards_per_rec") if kind == "rec"
                                               else ("carries", "rush_yds", "team_rush_yds", "yards_per_carry"))
    team_total_count = "team_completions" if kind == "rec" else "team_carries"
    rng = np.random.default_rng(seed)
    groups = [g for _, g in rows.groupby(["game_id", "team"]) if g[count].sum() > 0]
    results = []
    for shape in SHAPE_GRID:
        pits = {slot: [] for slot in slots_scored}
        for group in groups:
            counts = group[count].to_numpy(int)
            other = max(int(group[team_total_count].iat[0]) - counts.sum(), 0)
            counts = np.append(counts, other)
            scale = np.append(group[scale_column].to_numpy(float).clip(1 if kind == "carry" else 3, None), 10.0 if kind == "rec" else 4.0)
            total = float(group[team_yards].iat[0])
            owners = np.repeat(np.arange(len(counts)), counts)
            if len(owners) == 0:
                continue
            draws = rng.gamma(shape, scale[owners], size=(sims, len(owners)))
            share = draws / draws.sum(1, keepdims=True)
            per_player = np.stack([share[:, owners == i].sum(1) for i in range(len(counts))], axis=1) * total
            for i, slot in enumerate(group.slot):
                if slot in pits and counts[i] > 0:
                    value = group[yards].iat[i]
                    x = per_player[:, i]
                    pits[slot].append(np.mean(x < value) + rng.uniform() * np.mean(x == value))
        dispersion = {slot: 12 * np.var(v) for slot, v in pits.items() if v}
        results.append((shape, float(np.mean(np.abs(np.log(list(dispersion.values()))))), dispersion))
    best = min(results, key=lambda r: r[1])
    return best[0], {str(s): {k: round(v, 3) for k, v in d.items()} for s, _, d in results}
