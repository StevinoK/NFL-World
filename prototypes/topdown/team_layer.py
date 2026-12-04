"""Parametric team layers: Gaussian dependence on top of the nearby games' marginals.

The analog layer copies one nearby game's whole vector of realized/predicted ratios (both teams' 11 stats and
starter dropback shares). These layers keep the same per-stat marginals (the empirical distribution of each ratio
over the K nearby games) but replace "copy a whole game" with a Gaussian copula fit on all training games:

- copula: the full 24 x 24 normal-score correlation matrix;
- factor: a low-rank version, correlation = L L' + diag, with L from the top eigenvectors. This is the latent
  factor model (#2) at team level: a few shared game/team factors drive every stat of both teams.

If these match the analog layer, a parametric team model (the base of a full hierarchical model) is good enough.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

import data as d

COLUMNS = [f"{side}_{stat}" for side in ("home", "away") for stat in [*d.TEAM_STATS, "qb1_share"]]


def ratio_matrix(games):
    """(games, 24) realized/predicted ratios, and the starter share as is."""
    columns = []
    for side in ("home", "away"):
        for stat in d.TEAM_STATS:
            columns.append((games[f"{side}_{stat}"] / games[f"{side}_mu_{stat}"]).to_numpy(float))
        columns.append(games[f"{side}_qb1_share"].to_numpy(float))
    return np.column_stack(columns)


def normal_scores(matrix, rng):
    """Column-wise rank normal scores, ties broken at random."""
    n = len(matrix)
    out = np.empty_like(matrix)
    for j in range(matrix.shape[1]):
        order = np.lexsort((rng.random(n), matrix[:, j]))
        ranks = np.empty(n)
        ranks[order] = np.arange(1, n + 1)
        out[:, j] = norm.ppf((ranks - 0.5) / n)
    return out


class GaussianLayer:
    def __init__(self, train_ratios, factors=None, seed=0):
        rng = np.random.default_rng(seed)
        scores = normal_scores(train_ratios, rng)
        corr = np.corrcoef(scores, rowvar=False)
        values, vectors = np.linalg.eigh(corr)
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
        self.explained = float(values[:factors].sum() / values.sum()) if factors else 1.0
        if factors:
            loadings = vectors[:, :factors] * np.sqrt(values[:factors])
            corr = loadings @ loadings.T
            corr[np.diag_indices_from(corr)] = 1.0
        self.chol = np.linalg.cholesky(corr + 1e-9 * np.eye(len(corr)))

    def sample(self, pool_ratios, sims, rng):
        """Gaussian draws mapped through each column's empirical quantiles over the nearby games."""
        z = rng.standard_normal((sims, self.chol.shape[0])) @ self.chol.T
        u = norm.cdf(z)
        out = np.empty_like(u)
        for j in range(u.shape[1]):
            out[:, j] = np.quantile(pool_ratios[:, j], u[:, j], method="inverted_cdf")
        return out
