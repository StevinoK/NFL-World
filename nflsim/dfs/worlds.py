"""Projection error in the simulations, and a field that saw part of it (the NBA page's worlds, nbasim/dfs/worlds.py).

The engine's draws treat our projections as exact, and a field drawn from the consensus alone is blind to what the
real field knows that we don't. Fit on NBA replays (29 days, 3,821 players), the crowd's view was the consensus plus
CROWD_MIX of the way to our blended means plus a residual d (sd about 2 DraftKings points) that is information: actual
points moved with d about one for one. So in a world where d is true, the field has it and we, choosing lineups,
don't. What d doesn't cover is u, unknown to everyone: a factor with sd U_SD on a player's points per simulation.

None of these constants is fitted for the NFL yet; they are the NBA's, as BLEND is a guess (showdown.py). With them,
our lineups are scored in a world only against a field that was looking at that world, which takes away the edge a
consensus-only field hands us for free.

`add_worlds` splits the simulations into `k` worlds, each with its own d per player, in antithetic pairs (2j, 2j + 1)
so a player's mean doesn't move, and gives each world the crowd's projections. showdown.optimize then draws one field
per world. NBA multi-game slates also `recombine` games' draws into new nights; a Showdown slate is one game, so a
copied draw would only repeat a night (and could land in both the half that chooses and the half that judges).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

CROWD_MIX = 0.65      # crowd = consensus + CROWD_MIX * (our blend - consensus) + d
D_SD = 2.0            # sd of d, DraftKings points
D_MAX = 0.3           # and at most this share of the player's mean
U_SD = 0.10           # sd of the factor nobody knows
WORLDS = 40


def crowd_center(mean: pd.Series, consensus: pd.Series, live: pd.Series) -> pd.Series:
    """What the crowd projects before d: the consensus and CROWD_MIX of the way to our blended means, our means where
    no source has the player, 0 for players we don't simulate or have out."""
    cons = consensus.reindex(mean.index)
    base = mean.where(cons.isna(), cons + CROWD_MIX * (mean - cons))
    return base.clip(lower=0.0).where(live & (mean > 0), 0.0)


def add_worlds(slate, k: int = WORLDS, seed: int = 0, d_sd: float = D_SD, u_sd: float = U_SD):
    """A copy of the showdown Slate with `world` (world of each simulation), `crowd` (worlds x short_name projections)
    and simulated points carrying projection error: d known to that world's crowd as a shift of the player's mean,
    u known to nobody as a factor per simulation. Players at 0 in a simulation stay at 0."""
    points = slate.sims.to_numpy(np.float64)
    n_sims, n = points.shape
    k = max(2, 2 * (min(k, n_sims) // 2))
    rng = np.random.default_rng([seed, 11])
    keys = slate.sims.columns
    mean = slate.mean.reindex(keys).fillna(0.0).to_numpy()
    live = slate.matched.reindex(keys).fillna(False).astype(bool)
    sd = np.minimum(d_sd, D_MAX * mean)
    d = rng.standard_normal((k // 2, n)).clip(-2.5, 2.5) * sd
    d = np.repeat(d, 2, axis=0) * np.tile([1.0, -1.0], k // 2)[:, None]
    world = rng.permutation(np.arange(n_sims) % k)
    factor = np.where(mean > 0, 1 + d / np.maximum(mean, 1e-6), 1.0)
    pts = points * factor[world]
    if u_sd:
        s = np.sqrt(np.log1p(u_sd ** 2))
        pts = pts * np.exp(rng.standard_normal(pts.shape) * s - s * s / 2)
    center = crowd_center(slate.mean.reindex(keys).fillna(0.0), slate.consensus, live).to_numpy()
    crowd = np.where(center > 0, np.maximum(center + d, 0.0), 0.0)
    sims = pd.DataFrame(pts.astype(np.float32), index=slate.sims.index, columns=keys)
    return dataclasses.replace(slate, sims=sims, world=world, crowd=pd.DataFrame(crowd, columns=keys))
