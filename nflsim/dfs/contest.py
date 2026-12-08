"""Our Showdown entries against a field drawn from the fitted field model, with DraftKings' tie rule.

The field is the full contest: its lineups are drawn from `field_model`, so popular lineups appear many times. Entries
with equal scores split the prizes for the places they occupy together, which is what makes a heavily duplicated
lineup worth much less than its score suggests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nflsim.dfs.field_model import FieldModel, Slate, enumerate_lineups, lineup_features, pool_players


@dataclass
class Field:
    """Distinct field lineups (rows of six player keys, captain first) and how many entries play each."""

    lineups: list[list[str]]
    counts: np.ndarray

    @property
    def entries(self) -> int:
        return int(self.counts.sum())


def field_players(prices: pd.DataFrame, projections: pd.Series, favorite_team: str) -> pd.DataFrame:
    """A `players.csv`-shaped table for the field model from a DraftKings salary file.

    `projections` maps `short_name` to the public FLEX projection the field sees; `favorite_team` is the team the
    betting line favors."""
    rows = prices.assign(player_id=prices.short_name, name=prices.Name, team=prices.TeamAbbrev, position=prices.Position,
                         slot=np.where(prices["Roster Position"].eq("CPT"), "CPT", "FLEX"), salary=prices.Salary,
                         projected_points=prices.short_name.map(projections).fillna(0.0),
                         favorite=prices.TeamAbbrev.eq(favorite_team))
    return rows[["player_id", "name", "team", "position", "slot", "salary", "projected_points", "favorite"]]


@dataclass
class FieldWeights:
    """The field model's probability for every lineup it can enter on one slate (or in one world of it)."""

    keys: np.ndarray              # pool player keys
    lineups: np.ndarray           # (n, 6) indices into `keys`, captain first
    probabilities: np.ndarray

    def sample(self, entries: int, rng: np.random.Generator) -> Field:
        counts = rng.multinomial(entries, self.probabilities)
        drawn = np.flatnonzero(counts)
        return Field([list(self.keys[self.lineups[index]]) for index in drawn], counts[drawn].astype(np.int64))


def field_weights(model: FieldModel, players: pd.DataFrame) -> FieldWeights:
    pool = pool_players(players, model.pool)
    slate = Slate("upcoming", pool)
    slate.lineups = enumerate_lineups(pool)
    slate.features = lineup_features(pool, slate.lineups)
    return FieldWeights(pool.player_id.to_numpy(), slate.lineups, model.probabilities(slate))


def draw_field(model: FieldModel, players: pd.DataFrame, entries: int, rng: np.random.Generator) -> Field:
    return field_weights(model, players).sample(entries, rng)


def lineup_scores(lineups: list[list[str]], simulations: pd.DataFrame, captain_multiplier: float = 1.5) -> np.ndarray:
    """(lineups, simulations) scores; each lineup lists its captain's key first."""
    column = {name: index for index, name in enumerate(simulations.columns)}
    values = simulations.to_numpy(dtype=np.float32).T
    index = np.array([[column[player] for player in lineup] for lineup in lineups])
    weights = np.array([captain_multiplier, 1, 1, 1, 1, 1], dtype=np.float32)
    return np.einsum("lsn,s->ln", values[index], weights)


def payout_by_place(payouts: pd.DataFrame, places: int) -> np.ndarray:
    """Cash for places 1..places (index 0 unused)."""
    cash = np.zeros(places + 2)
    for row in payouts.itertuples(index=False):
        low, high = max(1, int(row.min_place)), min(places, int(row.max_place))
        if high >= low and np.isfinite(row.cash):
            cash[low:high + 1] = float(row.cash)
    return cash


def rounded(scores: np.ndarray) -> np.ndarray:
    """Scores to the hundredth, so the same lineup scored by different code paths ties exactly."""
    return np.round(np.asarray(scores, dtype=np.float64), 2).astype(np.float32)


@dataclass
class FieldScores:
    """A contest's field scored in every simulation: for each block of simulations (`cols`, indices into the
    simulations), the distinct lineups' scores there and how many entries play each. With worlds (worlds.py) each
    world's simulations are a block with that world's own field; every block holds the same number of entries."""

    blocks: list                  # (cols, scores (lineups, len(cols)), counts (lineups,))
    n_sims: int

    @classmethod
    def single(cls, scores: np.ndarray, counts: np.ndarray) -> "FieldScores":
        scores = np.asarray(scores)
        return cls([(np.arange(scores.shape[1]), scores, np.asarray(counts))], scores.shape[1])

    @property
    def total(self) -> int:
        return int(self.blocks[0][2].sum())

    def take(self, sims: np.ndarray) -> "FieldScores":
        """The field in simulations `sims`, in that order."""
        where = np.full(self.n_sims, -1, np.int64)
        where[sims] = np.arange(len(sims))
        out = []
        for cols, scores, counts in self.blocks:
            new = where[cols]
            on = new >= 0
            if on.any():
                out.append((new[on], scores[:, on], counts))
        return FieldScores(out, len(sims))

    def threshold(self, place: int) -> np.ndarray:
        """Per simulation, the score of the entry at `place` (1 = winner)."""
        T = np.empty(self.n_sims)
        for cols, scores, counts in self.blocks:
            for j, s in enumerate(cols):
                order = np.argsort(-scores[:, j])
                T[s] = scores[order[min(np.searchsorted(np.cumsum(counts[order]), place), len(order) - 1)], j]
        return T


def as_field(scores, counts=None) -> FieldScores:
    return scores if isinstance(scores, FieldScores) else FieldScores.single(scores, counts)


class Standings:
    """Sorted competitor scores per simulation, for placing a lineup and splitting ties. `scores`: a FieldScores, or
    one (lineups, simulations) array with `counts`."""

    def __init__(self, scores, counts: np.ndarray | None, cash: np.ndarray):
        field = as_field(scores, counts)
        self.sorted: list = [None] * field.n_sims  # per simulation: scores ascending
        self.below: list = [None] * field.n_sims   # [k]: entries in the k lowest-scoring rows
        for cols, block, block_counts in field.blocks:
            block, block_counts = rounded(block), np.asarray(block_counts, np.int32)
            for j, column in enumerate(cols):
                order = np.argsort(block[:, j], kind="stable")
                self.sorted[column] = block[order, j]
                self.below[column] = np.concatenate([[0], np.cumsum(block_counts[order])]).astype(np.int32)
        self.total = field.total
        self.cumulative_cash = np.concatenate([[0.0], np.cumsum(cash[1:])])  # cash for places 1..k
        self.places = len(cash) - 2

    def cash(self, scores: np.ndarray, extra_above: np.ndarray | None = None, extra_tied: np.ndarray | None = None) -> np.ndarray:
        """Cash each lineup in `scores` (lineups, simulations) wins entered once into these standings, with
        `extra_above` and `extra_tied` more competitors (our other entries) above or level with it."""
        scores = rounded(np.atleast_2d(scores))
        result = np.empty(scores.shape)
        for column in range(scores.shape[1]):
            sorted_column, below = self.sorted[column], self.below[column]
            values = scores[:, column]
            low = np.searchsorted(sorted_column, values, side="left")
            high = np.searchsorted(sorted_column, values, side="right")
            above = self.total - below[high]
            tied = below[high] - below[low]
            if extra_above is not None:
                above = above + extra_above[:, column]
                tied = tied + extra_tied[:, column]
            first = np.minimum(above + 1, self.places + 1)
            last = np.minimum(above + tied + 1, self.places)
            # Tied entries share the prizes of places first..last equally.
            shared = np.where(last >= first, self.cumulative_cash[last] - self.cumulative_cash[first - 1], 0.0)
            result[:, column] = shared / (tied + 1)
        return result


def portfolio_omega(profit: np.ndarray) -> np.ndarray:
    """Omega ratio at zero for each row of per-simulation profit: total gains over total losses."""
    gains = np.maximum(profit, 0.0).sum(axis=-1)
    losses = np.maximum(-profit, 0.0).sum(axis=-1)
    safe = np.where(losses > 0, losses, 1.0)
    return np.where(losses > 0, gains / safe, np.where(gains > 0, np.inf, 0.0))


def shortfall(profit: np.ndarray, slates: int = 1, bins: int | None = None, chunk: int = 32) -> np.ndarray:
    """E[max(-S, 0)] per row, S the sum of `slates` independent slates each drawn from the row's per-simulation
    profit. Exact up to binning: a slate's profit is cut at (slates - 1) times the worst loss, which leaves S's
    negative part unchanged (one slate that high already makes S positive), spread over two neighbouring bins so
    each slate keeps its mean, and the sum's distribution is that histogram's `slates`-fold convolution by FFT.
    From the NBA repo (nbasim/dfs/contest.py)."""
    P = np.atleast_2d(np.asarray(profit, float))
    if slates <= 1:
        return np.maximum(-P, 0.0).mean(axis=1)
    L = max(float(-P.min()), 1e-9)
    bins = bins or max(8, min(32, 640 // slates))
    d = L / bins
    width = slates * bins                                  # one slate's support in bins: -L .. (slates - 1) L
    Q = (np.clip(P, -L, (slates - 1) * L) + L) / d
    lo = np.minimum(np.floor(Q).astype(np.int64), width - 1)
    fr = Q - lo
    zero = slates * bins                                   # bin of S = 0 in the sum
    nfft = 1 << int(np.ceil(np.log2(slates * width + 1)))
    loss = (zero - np.arange(zero)) * d
    out = np.empty(len(P))
    for s in range(0, len(P), chunk):
        q, f = lo[s:s + chunk], fr[s:s + chunk]
        r, m = q.shape
        idx = (np.arange(r)[:, None] * (width + 1) + q).ravel()
        h = (np.bincount(idx, (1 - f).ravel(), r * (width + 1))
             + np.bincount(idx + 1, f.ravel(), r * (width + 1))).reshape(r, width + 1) / m
        pmf = np.fft.irfft(np.fft.rfft(h, nfft, axis=1) ** slates, nfft, axis=1)[:, :zero]
        out[s:s + chunk] = np.clip(pmf, 0.0, None) @ loss
    return out


def omega_over(profit: np.ndarray, slates: int = 1) -> np.ndarray:
    """Omega at zero of the total profit over `slates` independent slates like this one: gains over losses of the
    sum, = 1 + E[S] / E[max(-S, 0)] since E[S] = E[S+] - E[S-]. slates = 1 is portfolio_omega."""
    P = np.atleast_2d(np.asarray(profit, float))
    mu = P.mean(axis=1)
    sf = shortfall(P, slates)
    return np.where(sf > 0, 1 + slates * mu / np.where(sf > 0, sf, 1.0), np.where(mu > 0, np.inf, 0.0))


OBJECTIVES = ("omega", "cash")


@dataclass
class Contest:
    """One contest we enter: its drawn field (scores per simulation and entries per distinct lineup), payout table,
    entry fee and how many entries we put in it."""

    field_scores: object          # a FieldScores, or (distinct field lineups, simulations) scores
    field_counts: np.ndarray | None     # entries per distinct field lineup (None with a FieldScores)
    payouts: pd.DataFrame
    entry_fee: float
    entries: int
    name: str = ""

    def __post_init__(self):
        self.field_scores = as_field(self.field_scores, self.field_counts)
        self.field_counts = None

    def cash_table(self) -> np.ndarray:
        return payout_by_place(self.payouts, self.field_scores.total + self.entries)


class _ContestDraft:
    """Our picks so far in one contest, and what each shortlisted candidate would add to that contest's cash."""

    def __init__(self, candidates: np.ndarray, contest: Contest, shortlist: int):
        self.contest = contest
        self.standings = Standings(contest.field_scores, None, contest.cash_table())
        single = self.standings.cash(candidates).mean(axis=1)
        self.rows = np.argsort(-single)[:shortlist]
        self.pool = rounded(candidates[self.rows])
        self.above = np.zeros(self.pool.shape, dtype=np.int64)  # [c, s]: our picks here outscoring candidate c
        self.tied = np.zeros(self.pool.shape, dtype=np.int64)
        self.picked: list[int] = []  # rows of `pool`
        self.refresh()

    @property
    def open(self) -> int:
        return self.contest.entries - len(self.picked)

    def refresh(self) -> None:
        """`total`: cash our picks here win per simulation. `with_candidate`: that total if each candidate were added,
        counting the cash it takes from our picks it outscores or ties (tied entries split prizes)."""
        own = self.standings.cash(self.pool, self.above, self.tied)
        self.total = np.zeros(self.pool.shape[1])
        taken = np.zeros(self.pool.shape)
        if self.picked:
            scores = self.pool[self.picked]
            pick_above, pick_tied = self.above[self.picked], self.tied[self.picked] - 1  # A pick ties with itself.
            now = self.standings.cash(scores, pick_above, pick_tied)
            self.total = now.sum(axis=0)
            lose_above = now - self.standings.cash(scores, pick_above + 1, pick_tied)
            lose_tied = now - self.standings.cash(scores, pick_above, pick_tied + 1)
            for index in range(len(self.picked)):
                columns = np.flatnonzero((lose_above[index] != 0) | (lose_tied[index] != 0))
                if len(columns):
                    block, target = self.pool[:, columns], scores[index, columns]
                    taken[:, columns] += (block > target) * lose_above[index, columns] + (block == target) * lose_tied[index, columns]
        self.with_candidate = self.total[None, :] + own - taken

    def add(self, index: int) -> None:
        self.picked.append(index)
        self.above += self.pool[index][None, :] > self.pool
        self.tied += self.pool[index][None, :] == self.pool
        self.refresh()


def draft_contests(candidates: np.ndarray, contests: list[Contest], objective: str = "omega",
                   shortlist: int = 2_000, slates: int = 1, screen: int = 100, lineups: np.ndarray | None = None,
                   max_exposure: float | None = None) -> tuple[list[list[int]], list[np.ndarray]]:
    """Fill our entries in every contest at once, greedily adding the (lineup, contest) pair that most improves the
    whole portfolio's profit per simulation.

    All contests are scored on the same simulations, so profit in one simulation adds across contests and the
    objective sees how our contests rise and fall together. Within a contest our entries compete with and split
    against each other; across contests they don't. `objective` "omega" maximizes the portfolio's Omega ratio
    (gains over losses at zero profit), with expected profit breaking ties, including the case where nothing ever
    profits; "cash" maximizes expected profit. Each contest's shortlist is its `shortlist` best candidates on their
    own. `slates` > 1 (omega only): Omega of the total over that many independent slates like this one (omega_over),
    scored exactly on the `screen` best rows by mean and by mean over sd, as on the NBA page. No candidate row is
    entered twice anywhere on the slate, in one contest or across them (rows must be distinct lineups), so with fewer
    candidates than entries some entries stay empty. `max_exposure` (with `lineups`, each candidate's player indices):
    a contest takes no lineup that would put one player in more than that share of its entries (at least one).
    Returns, per contest, the chosen candidate indices and their per-entry, per-simulation profit."""
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    capped = max_exposure is not None and lineups is not None
    states = [_ContestDraft(candidates, contest, shortlist) for contest in contests]
    if capped:
        lineups = np.asarray(lineups)
        uses = [np.zeros(int(lineups.max()) + 1, np.int64) for _ in states]
        limit = [max(1, int(np.floor(max_exposure * contest.entries + 1e-9))) for contest in contests]
    used = np.zeros(len(candidates), bool)  # entered somewhere already: never again on this slate
    fees = 0.0
    for _ in range(sum(contest.entries for contest in contests)):
        everything = sum(state.total for state in states)
        best = None  # ((omega, expected), contest, row); the first best contest and row win exact ties.
        for number, state in enumerate(states):
            if state.open <= 0:
                continue
            profit = everything[None, :] - state.total[None, :] + state.with_candidate - (fees + state.contest.entry_fee)
            expected = profit.mean(axis=1)
            ok = ~used[state.rows]
            if capped:
                ok &= (uses[number][lineups[state.rows]] < limit[number]).all(axis=1)
            if not ok.any():
                continue
            if objective == "omega" and slates > 1:
                omega = np.full(len(expected), -np.inf)
                available = np.flatnonzero(ok)
                sharpe = expected[available] / np.maximum(profit[available].std(axis=1), 1e-9)
                keep = np.union1d(available[np.argsort(-expected[available])[:screen]],
                                  available[np.argsort(-sharpe)[:screen]])
                omega[keep] = omega_over(profit[keep], slates)
                row = int(np.lexsort((-np.arange(len(expected)), expected, omega))[-1])
                value = (float(omega[row]), float(expected[row]))
            elif objective == "omega":
                omega, expected = np.where(ok, portfolio_omega(profit), -np.inf), np.where(ok, expected, -np.inf)
                row = int(np.lexsort((-np.arange(len(expected)), expected, omega))[-1])
                value = (float(omega[row]), float(expected[row]))
            else:
                row = int(np.argmax(np.where(ok, expected, -np.inf)))
                value = (float(expected[row]),)
            if best is None or value > best[0]:
                best = (value, number, row)
        if best is None:  # the cap or no unused lineups left: fewer entries
            break
        _, number, row = best
        states[number].add(row)
        used[states[number].rows[row]] = True
        if capped:
            uses[number][lineups[states[number].rows[row]]] += 1
        fees += states[number].contest.entry_fee
    chosen = [[int(state.rows[index]) for index in state.picked] for state in states]
    profits = [portfolio_cash(candidates[picks], contest.field_scores, None, contest.cash_table()) - contest.entry_fee
               if picks else np.zeros((0, candidates.shape[1])) for picks, contest in zip(chosen, contests)]
    return chosen, profits


def draft(candidates: np.ndarray, field_scores: np.ndarray, field_counts: np.ndarray, payouts: pd.DataFrame, entry_fee: float,
          picks: int, shortlist: int = 2_000, objective: str = "omega") -> tuple[list[int], np.ndarray]:
    """`draft_contests` for one contest: the picks and each pick's per-simulation profit."""
    chosen, profits = draft_contests(candidates, [Contest(field_scores, field_counts, payouts, entry_fee, picks)], objective, shortlist)
    return chosen[0], profits[0]


def portfolio_cash(ours: np.ndarray, field_scores: np.ndarray, field_counts: np.ndarray, cash: np.ndarray) -> np.ndarray:
    """Cash per entry and simulation when all of `ours` are entered together with the field."""
    standings = Standings(field_scores, field_counts, cash)
    ours = rounded(ours)
    above = (ours[None, :, :] > ours[:, None, :]).sum(axis=1)  # [i]: our other entries outscoring entry i
    tied = (ours[None, :, :] == ours[:, None, :]).sum(axis=1) - 1
    return standings.cash(ours, above, tied)
