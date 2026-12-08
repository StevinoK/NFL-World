"""DraftKings NFL Showdown, built the way the NBA DFS page builds entries.

1. The slate: a Showdown draft group's salaries from the DraftKings lobby (draftkings.py), matched to a Game Simulator
   run that has the game (each player's DraftKings points in every simulation, players.csv). A priced player we
   didn't simulate scores 0 in every simulation, and so does one DraftKings lists as Out.
   Our means are blended with the consensus (the mean of the public projections that answered: RotoWire's Showdown
   slate, DailyFantasyFuel, Sleeper, ESPN): each player's draws are scaled so his mean is BLEND * ours +
   (1 - BLEND) * consensus. Spreads, correlations and who plays stay ours. Unlike the NBA weight, BLEND here is not
   fitted on past slates.
2. Worlds (worlds.py, the NBA page's): the simulations are split into 40 worlds, each with its own projection error
   per player in antithetic pairs; that world's crowd sees part of it (the consensus, CROWD_MIX of the way to our
   means, plus the error), and a factor nobody knows moves each player's points per simulation.
3. The fields: field_model.py's model, fitted to real Showdown contests, draws one field of each contest's full size
   per world from that world's crowd projections and the team our simulations favor.
4. Our candidates, as the NBA's "Beat the top, hedged" generator: half trade off mean, variance and covariance with
   the biggest contest's first-place, top 0.1% and top 1% scores (each stream diversified: no two lineups share more
   than four players), half the same under projections moved by a fresh error per batch. Showdown lineups can be
   enumerated, so each lineup is the exact best of every valid one (the NBA climbs to it with an integer program).
5. contest.draft_contests picks the entries for every chosen contest at once on half the worlds (Omega of the total
   over 20 slates like this one, or expected profit), entering no lineup twice on the slate; profit is reported on
   the other half, whole worlds held out with their antithetic pairs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from nflsim.dfs.contest import Contest, FieldScores, draft_contests, field_players, field_weights, lineup_scores, portfolio_cash
from nflsim.dfs.field_model import FieldModel
from nflsim.dfs.optimizer import align_simulation_columns, name_keys
from nflsim.dfs.worlds import WORLDS, add_worlds, crowd_center

CAPTAIN = 1.5
BLEND = 0.5                # weight on our simulations' means; the rest on the consensus (not fitted for the NFL)
SALARY_FLOOR = 48_000
SALARY_CAP = 50_000
FIELD_MODEL = Path(__file__).with_name("field_model.json")
OUT = {"O", "OUT", "IR", "PUP", "SUSP", "NFI"}


# -- salaries ----------------------------------------------------------------------------------------------------------

def prices_from_salaries(raw: pd.DataFrame) -> pd.DataFrame:
    """The DraftKings salary file with the `short_name` key the simulations use (optimizer.load_prices), one kicker per
    team (the higher salary: DraftKings sometimes prices an elevated practice-squad kicker as well), and `out`."""
    prices = raw.rename(columns=lambda c: str(c).strip()).copy()
    dst = prices.Position.eq("DST")
    prices.loc[dst, "Name"] = prices.loc[dst, "Name"].astype(str).str.split().str[0] + " Defense"
    prices["short_name"] = name_keys(prices.Name)
    prices.loc[dst, "short_name"] = prices.loc[dst, "TeamAbbrev"].astype(str) + ".Defense"
    kicker = prices.Position.eq("K")
    prices.loc[kicker, "short_name"] = prices.loc[kicker, "TeamAbbrev"].astype(str) + ".Kicker"
    starters = prices[kicker].sort_values("Salary", ascending=False).drop_duplicates(["TeamAbbrev", "Roster Position"])
    prices = prices[~kicker | prices.index.isin(starters.index)]
    prices["captain"] = prices["Roster Position"].eq("CPT")
    status = prices.get("Status", pd.Series("", index=prices.index)).fillna("").astype(str).str.upper().str.strip()
    prices["out"] = status.isin(OUT)
    prices["ID"] = prices["ID"].astype(np.int64)
    return prices.reset_index(drop=True)


def game_teams(raw: pd.DataFrame) -> tuple[str, str]:
    """(away, home) from the salary file's Game Info ("HOU@PIT 12/06/2026 08:20PM ET")."""
    away, home = raw["Game Info"].astype(str).str.extract(r"^(\w+)@(\w+)").iloc[0]
    return str(away), str(home)


# -- simulations -------------------------------------------------------------------------------------------------------

ALIASES = {"LA": "LAR", "JAC": "JAX", "WSH": "WAS", "OAK": "LV", "SD": "LAC", "STL": "LAR"}


def _team(code: str) -> str:
    return ALIASES.get(str(code), str(code))


def run_games(folder: Path) -> pd.DataFrame:
    """game_id, home_team, away_team of a run (DraftKings' abbreviations), one row per game."""
    games = pd.read_csv(Path(folder) / "games.csv", usecols=["game_id", "home_team", "away_team"]).drop_duplicates("game_id")
    return games.assign(home_team=games.home_team.map(_team), away_team=games.away_team.map(_team))


def find_game(folder: Path, teams: tuple[str, str]) -> str | None:
    """The run's game between these two teams (either way round), or None."""
    try:
        games = run_games(folder)
    except (OSError, ValueError, KeyError):
        return None
    pair = {_team(t) for t in teams}
    hit = games[[{h, a} == pair for h, a in zip(games.home_team, games.away_team)]]
    return str(hit.game_id.iloc[0]) if len(hit) else None


def runs_with_game(runs: list[Path], teams: tuple[str, str]) -> list[tuple[Path, str]]:
    """(run folder, game_id) for each run that simulated this game, in the order given (newest first)."""
    out = []
    for folder in runs:
        game = find_game(folder, teams)
        if game:
            out.append((Path(folder), game))
    return out


def game_simulations(folder: Path, game_id: str) -> tuple[pd.DataFrame, str]:
    """(simulations x short_name DraftKings points for one game, the team our simulations favor)."""
    players = pd.read_csv(Path(folder) / "players.csv",
                          usecols=["game_id", "simulation", "team", "player_name", "position", "fantasy_points"])
    players = players[players.game_id.astype(str).eq(game_id)]
    if players.empty:
        raise ValueError(f"{game_id} isn't in {folder}")
    team_rows = players.position.isin(["K", "DST"])
    label = np.where(players.position.eq("K"), "Kicker", "Defense")
    players.loc[team_rows, "player_name"] = players.loc[team_rows, "team"].map(_team) + " " + label[team_rows.to_numpy()]
    wide = players.pivot_table(index="simulation", columns="player_name", values="fantasy_points", aggfunc="sum").fillna(0.0)
    wide.columns.name = None
    sims, _, _ = align_simulation_columns(wide)
    sims = sims.T.groupby(level=0).sum().T          # two simulated players on one key: one column
    games = pd.read_csv(Path(folder) / "games.csv", usecols=["game_id", "home_team", "away_team", "home_score", "away_score"])
    games = games[games.game_id.astype(str).eq(game_id)]
    margin = float((games.home_score - games.away_score).mean())
    favored = _team(games.home_team.iloc[0] if margin >= 0 else games.away_team.iloc[0])
    return sims.astype(np.float32), favored


def run_time(folder: Path) -> float:
    return (Path(folder) / "players.csv").stat().st_mtime


def run_week(folder: Path, game_id: str) -> tuple[int, int]:
    season, week = str(game_id).split("_")[:2]
    return int(season), int(week)


def consensus(season: int, week: int, teams: tuple[str, str], day: str) -> tuple[pd.Series, list[str]]:
    """The mean of the public DraftKings projections that answer (short_name keyed), and their names: RotoWire's
    Showdown slate for this game, DailyFantasyFuel's for the day, Sleeper's and ESPN's for the week."""
    from nflsim.dfs import public_projections as pp
    away, home = teams
    got = {}
    slates = pp.fetch_rotowire_slates()
    names = slates.slateName.astype(str)
    hit = slates[slates.contestType.eq("Showdown") & names.str.contains(away) & names.str.contains(home)]
    if len(hit):
        got["RotoWire"] = pp.fetch_rotowire_projections(int(hit.slateID.iloc[0]))
    got["DailyFantasyFuel"] = pp.fetch_dailyfantasyfuel_projections(day)
    got["Sleeper"] = pp.fetch_sleeper_projections(int(season), int(week))
    got["ESPN"] = pp.fetch_espn_projections(int(season), int(week))
    got = {k: v for k, v in got.items() if v is not None and not v.empty}
    return pp.blend_projections(*got.values()), list(got)


# -- the slate ---------------------------------------------------------------------------------------------------------

@dataclass
class Slate:
    group: int
    label: str
    prices: pd.DataFrame            # one row per DraftKings price point (CPT and FLEX), with short_name
    sims: pd.DataFrame              # simulations x short_name, blended; 0 for players we didn't simulate or Out
    ours: pd.Series                 # short_name -> our mean before blending
    consensus: pd.Series            # short_name -> the public projections' mean (NaN where none has him)
    mean: pd.Series                 # short_name -> mean after blending
    matched: pd.Series              # short_name -> simulated by us
    field_mean: pd.Series           # short_name -> what the field projects before the error it sees (worlds.py)
    favored: str
    run: str
    game_id: str
    run_at: float
    blend: float
    sources: list = field(default_factory=list)
    world: np.ndarray | None = None     # world of each simulation (worlds.py)
    crowd: pd.DataFrame | None = None   # (worlds, short_name) the crowd's projections in each world

    @property
    def players(self) -> pd.DataFrame:
        """One row per player (FLEX price point), with his captain salary."""
        flex = self.prices[~self.prices.captain].drop_duplicates("short_name")
        cpt = self.prices[self.prices.captain].drop_duplicates("short_name").set_index("short_name").Salary
        return flex.assign(cpt_salary=flex.short_name.map(cpt))


def load_slate(group: int, label: str, raw_salaries: pd.DataFrame, run_folder: Path, game_id: str,
               consensus: pd.Series, sources: list[str], blend: float = BLEND) -> Slate:
    prices = prices_from_salaries(raw_salaries)
    sims, favored = game_simulations(run_folder, game_id)
    keys = pd.Index(prices.short_name.unique())
    matched = pd.Series(keys.isin(sims.columns), index=keys)
    ours_sims = sims.reindex(columns=keys, fill_value=0.0)
    out = prices.drop_duplicates("short_name").set_index("short_name").out.reindex(keys).fillna(False).astype(bool)
    ours_sims.loc[:, out.to_numpy()] = 0.0
    ours = ours_sims.mean()
    consensus = pd.Series(consensus, dtype=float).reindex(keys)
    use = consensus.notna() & (ours > 0)
    target = ours.where(~use, blend * ours + (1 - blend) * consensus)
    factor = (target / ours.where(ours > 0)).fillna(1.0)
    blended = (ours_sims * factor.to_numpy()).astype(np.float32)
    mean = blended.mean()
    field_mean = crowd_center(mean, consensus, matched & ~out)
    return Slate(int(group), label, prices, blended, ours, consensus, mean, matched, field_mean, favored,
                 str(run_folder), game_id, run_time(run_folder), float(blend), list(sources))


# -- our lineups -------------------------------------------------------------------------------------------------------

def enumerate_lineups(slate: Slate, salary_floor: int = SALARY_FLOOR, salary_cap: int = SALARY_CAP) -> np.ndarray:
    """Every valid lineup of players we simulate (mean above 0) as rows of `slate.prices` indices, captain first:
    six different players, both teams, salary floor to cap."""
    import itertools
    p = slate.prices
    live = p.short_name.map(slate.mean).fillna(0).to_numpy() > 0
    salary, team, key = p.Salary.to_numpy(), p.TeamAbbrev.to_numpy(), p.short_name.to_numpy()
    flex_rows = np.flatnonzero(live & ~p.captain.to_numpy())
    out = []
    for c in np.flatnonzero(live & p.captain.to_numpy()):
        rows = flex_rows[key[flex_rows] != key[c]]
        if len(rows) < 5:
            continue
        combos = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(len(rows)), 5)), np.int64).reshape(-1, 5)
        L = rows[combos]
        total = salary[L].sum(axis=1) + salary[c]
        L = L[(total >= salary_floor) & (total <= salary_cap)]
        L = L[(team[L] != team[c]).any(axis=1)]
        if len(L):
            out.append(np.column_stack([np.full(len(L), c), L]))
    return np.concatenate(out) if out else np.zeros((0, 6), np.int64)


def score_lineups(slate: Slate, L: np.ndarray) -> np.ndarray:
    """(lineups, simulations) DraftKings points."""
    col = {k: i for i, k in enumerate(slate.sims.columns)}
    P = np.ascontiguousarray(slate.sims.to_numpy(np.float32).T)
    idx = np.vectorize(col.get)(slate.prices.short_name.to_numpy()[L])
    w = np.array([CAPTAIN, 1, 1, 1, 1, 1], np.float32)
    out = np.zeros((len(L), P.shape[1]), np.float32)
    for s in range(6):
        out += P[idx[:, s]] * w[s]
    return out


def key_index(slate: Slate, L: np.ndarray) -> np.ndarray:
    """(lineups, 6) column of each player in `slate.sims`: one index per player whether he is captain or FLEX."""
    return slate.sims.columns.get_indexer(slate.prices.short_name.to_numpy())[L]


def lineup_weights(slate: Slate, L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(scoring weight, membership) per lineup and player column: 1.5 for the captain, 1 for a FLEX."""
    K = key_index(slate, L)
    W = np.zeros((len(L), slate.sims.shape[1]))
    rows = np.arange(len(L))
    for s in range(6):
        W[rows, K[:, s]] += CAPTAIN if s == 0 else 1.0
    return W, (W > 0).astype(np.float32)


# -- candidates: beat the field's top (the NBA's mvc.py, solved exactly over the enumerated lineups) ---------------------

GENERATORS = {"mvc-boot": "Beat the top, hedged", "mvc": "Beat the top", "sims": "Best per simulation", "both": "Both"}
BOOT_SD = 3.7        # points of projection error per player in a perturbed batch (the NBA's; not fitted for the NFL)
BOOT_PER = 5         # lineups per perturbed batch
MAX_OVERLAP = 4      # players a lineup may share with each earlier one in its stream


def top_thresholds(f: FieldScores) -> dict[str, np.ndarray]:
    """Scores to beat per simulation: first place, the top 0.1% and the top 1% of the field's entries."""
    return {"first": f.threshold(1), "top 0.1%": f.threshold(max(1, f.total // 1000)),
            "top 1%": f.threshold(max(1, f.total // 100))}


def _moments(points: np.ndarray, T: np.ndarray):
    mu = points.mean(axis=0)
    Xc = points - mu
    return mu, Xc.T @ Xc / (len(points) - 1), Xc.T @ (T - T.mean()) / (len(points) - 1)


def aim(W: np.ndarray, M: np.ndarray, mu, Sigma, c, T: np.ndarray, n: int, rounds: int = 3,
        max_overlap: int = MAX_OVERLAP) -> list[int]:
    """`n` lineups (rows of W) aimed at beating T. A lineup's chance is about Phi((mu_S - mu_T) / sd(S - T)); as in the
    NBA's mvc.py each solves max mu'w + lambda (w'Sigma w - 2 c'w), with lambda at the ratio's fixed point for the
    best lineup, here exactly over every lineup. Each next lineup shares at most `max_overlap` players with every
    earlier one."""
    mean = W @ mu
    q = np.einsum("ij,ij->i", W @ Sigma, W) - 2 * (W @ c)
    var_t = float(T.var(ddof=1))
    i, lam = int(np.argmax(mean)), 0.0
    for _ in range(rounds):
        lam = max(0.0, (float(T.mean()) - mean[i]) / (2 * max(q[i] + var_t, 1e-9)))
        i = int(np.argmax(mean + lam * q))
    value = mean + lam * q
    ok = np.ones(len(W), bool)
    out = []
    while len(out) < n and ok.any():
        i = int(np.argmax(np.where(ok, value, -np.inf)))
        out.append(i)
        ok &= (M @ M[i]) <= max_overlap
    return out


def candidates(slate: Slate, L: np.ndarray, points: np.ndarray, Ts: dict[str, np.ndarray], n: int, generator: str,
               rng: np.random.Generator, progress=print) -> np.ndarray:
    """Rows of L: about `n` candidates from `generator` (GENERATORS), on `points` (the simulations the draft learns
    from, columns as slate.sims) against those simulations' thresholds `Ts`."""
    W, M = lineup_weights(slate, L)
    parts = []
    if generator in ("mvc", "mvc-boot", "both"):
        mu, Sigma = _moments(points, next(iter(Ts.values())))[:2]
        cs = {k: _moments(points, T)[2] for k, T in Ts.items()}
        n_main = n - n // 2 if generator == "mvc-boot" else n
        per = int(np.ceil(n_main / len(Ts)))
        for k, T in Ts.items():
            got = aim(W, M, mu, Sigma, cs[k], T, per)
            parts.append(got)
            progress(f"  {k}: {len(got)} lineups aimed at the field's {k} score")
        if generator == "mvc-boot":
            names = list(Ts)
            for b in range(int(np.ceil((n // 2) / BOOT_PER))):
                f = np.clip(1 + rng.standard_normal(len(mu)) * BOOT_SD / np.maximum(mu, 1.0), 0.5, 1.5)
                k = names[b % len(names)]
                parts.append(aim(W, M, mu * f, Sigma * np.outer(f, f), cs[k] * f, Ts[k], BOOT_PER))
            progress(f"  hedged: {sum(map(len, parts[len(Ts):]))} lineups from {int(np.ceil((n // 2) / BOOT_PER))} "
                     "perturbed projections")
    if generator in ("sims", "both"):
        rows = rng.choice(len(points), min(n, len(points)), replace=False)
        V = np.vstack([points.mean(axis=0)[None], points[rows]])
        parts.append(list(np.argmax(W @ V.T, axis=0)))
        progress(f"  best per simulation: {len(rows) + 1} simulations")
    return np.unique(np.concatenate([np.asarray(p, np.int64) for p in parts]))


# -- the build ---------------------------------------------------------------------------------------------------------

@dataclass
class Plan:
    contests: list                  # dicts: contest_id, name, entry_fee, size, entries, payouts
    chosen: list                    # per contest, (entries, 6) prices rows, captain first
    profit_test: list               # per contest, (entries, held-out simulations) profit per entry
    field_own: pd.DataFrame         # short_name, cpt, flex: share of the drawn fields' entries
    candidates: int
    lineups: int
    objective: str
    slates: int
    generator: str = "mvc-boot"
    worlds: int = 0
    profit_train: list | None = None


def split(slate: Slate, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Simulations the draft learns from and those it is judged on: whole worlds, antithetic pairs together (worlds
    0 .. 2 (k // 4) - 1 learn), or a random half without worlds."""
    sims = np.random.default_rng(seed).permutation(len(slate.sims))
    if slate.world is None:
        return np.sort(sims[: len(sims) // 2]), np.sort(sims[len(sims) // 2:])
    first = slate.world[sims] < 2 * (len(slate.crowd) // 4)
    return np.sort(sims[first]), np.sort(sims[~first])


def draw_fields(slate: Slate, model: FieldModel, sizes: list[int], rng: np.random.Generator, threads: int = 4):
    """Per contest, its field scored in every simulation (FieldScores, a block per world) and the field's lineups and
    counts in all worlds. One field model enumeration per world serves every contest."""
    from concurrent.futures import ThreadPoolExecutor
    keys = slate.sims.columns
    k = 1 if slate.world is None else len(slate.crowd)
    seeds = rng.integers(0, 2 ** 63, k)

    def one(w: int):
        proj = slate.field_mean if slate.world is None else pd.Series(slate.crowd.iloc[w].to_numpy(), index=keys)
        fw = field_weights(model, field_players(slate.prices, proj, slate.favored))
        g = np.random.default_rng(seeds[w])
        cols = np.arange(len(slate.sims)) if slate.world is None else np.flatnonzero(slate.world == w)
        sims = slate.sims.iloc[cols]
        out = []
        for size in sizes:
            fld = fw.sample(size, g)
            out.append(((cols, lineup_scores(fld.lineups, sims), fld.counts), fld))
        return out

    with ThreadPoolExecutor(threads) as ex:
        worlds = list(ex.map(one, range(k)))
    return [(FieldScores([w[i][0] for w in worlds], len(slate.sims)), [w[i][1] for w in worlds]) for i in range(len(sizes))]


def optimize(slate: Slate, contests: list[dict], model: FieldModel, n_cand: int = 200, objective: str = "omega",
             slates: int = 20, salary_floor: int = SALARY_FLOOR, seed: int = 0,
             progress: Callable[[str], None] = print, generator: str = "mvc-boot", worlds: bool = True,
             max_exposure: float | None = None) -> Plan:
    """The NBA page's build (nbasim/dfs/optimizer.optimize) for one Showdown game. `generator`: GENERATORS.
    `worlds`: give the simulations projection error, part of it known to each world's field (worlds.py).
    `max_exposure`: at most this share of a contest's entries on any one player (None: no limit)."""
    if generator not in GENERATORS:
        raise ValueError(f"generator must be one of {list(GENERATORS)}")
    rng = np.random.default_rng(seed)
    if worlds and slate.world is None:
        slate = add_worlds(slate, WORLDS, seed)
    train, test = split(slate, seed)
    L = enumerate_lineups(slate, salary_floor)
    if not len(L):
        raise ValueError("no valid lineups: lower the salary floor or check that the run has this game's players")
    total = sum(int(c["entries"]) for c in contests)
    sizes = []
    for c in contests:
        sizes.append(int(c["size"]) - int(c["entries"]))
        if sizes[-1] <= 0:
            raise ValueError(f"{c['name']}: our {c['entries']} entries fill the whole contest")
    k = 0 if slate.world is None else len(slate.crowd)
    progress(f"{len(L):,} valid lineups of {int((slate.mean > 0).sum())} simulated players; drawing "
             + (f"fields for {k} worlds" if k else "one field per contest") + f" ({slate.favored} favored)")
    built = draw_fields(slate, model, sizes, rng)
    for c, (f, flds) in zip(contests, built):
        progress(f"{c['name']}: {f.total:,} entries a field, {np.mean([len(x.lineups) for x in flds]):,.0f} distinct lineups")
    if n_cand < 2 * total:
        progress(f"{n_cand} candidates for {total} entries: building {2 * total} so no lineup has to repeat")
        n_cand = 2 * total
    big = max(range(len(contests)), key=lambda i: float(contests[i]["entry_fee"]) * int(contests[i]["entries"]))
    Ts = {name: T[train] for name, T in top_thresholds(built[big][0]).items()}
    progress(f"building about {n_cand} candidates ({GENERATORS[generator]}) against {contests[big]['name']}'s top")
    points = slate.sims.to_numpy(np.float64)
    C = L[candidates(slate, L, points[train], Ts, n_cand, generator, rng, progress)]
    scores = score_lineups(slate, C)
    cs = [Contest(f.take(train), None, c["payouts"], float(c["entry_fee"]), int(c["entries"]), c["name"])
          for c, (f, _) in zip(contests, built)]
    progress(f"drafting {total} entries in {len(contests)} contest(s) from {len(C)} candidates "
             f"({'Omega over ' + str(slates) + ' slates' if objective == 'omega' else 'expected profit'})")
    chosen, profit_train = draft_contests(scores[:, train], cs, objective=objective,
                                          slates=slates if objective == "omega" else 1,
                                          lineups=key_index(slate, C), max_exposure=max_exposure)
    if sum(map(len, chosen)) < total:
        progress(f"only {sum(map(len, chosen))} of {total} entries filled (each lineup is entered once)")
    profit = []
    for rows, con, (f, _) in zip(chosen, cs, built):
        profit.append(portfolio_cash(scores[rows][:, test], f.take(test), None, con.cash_table()) - con.entry_fee
                      if len(rows) else np.zeros((0, len(test))))
    own = []
    for flds in (b[1] for b in built):
        for fld in flds:
            lu = np.asarray(fld.lineups)
            own.append(pd.DataFrame({"short_name": lu[:, 0], "slot": "cpt", "n": fld.counts}))
            own += [pd.DataFrame({"short_name": lu[:, j], "slot": "flex", "n": fld.counts}) for j in range(1, 6)]
    O = pd.concat(own).groupby(["short_name", "slot"]).n.sum().unstack(fill_value=0) / (sum(sizes) * max(k, 1))
    port = sum(p.sum(axis=0) for p in profit if len(p))
    progress(f"expected profit on held-out {'worlds' if k else 'simulations'} ${float(np.mean(port)):+,.2f}")
    return Plan(contests, [C[r] for r in chosen], profit, O.reindex(columns=["cpt", "flex"], fill_value=0.0).reset_index(),
                len(C), len(L), objective, slates, generator, k, profit_train)


# -- tables ------------------------------------------------------------------------------------------------------------

def lineup_table(slate: Slate, L: np.ndarray) -> pd.DataFrame:
    p = slate.prices
    names = p.Name.to_numpy()
    out = pd.DataFrame({("CPT" if i == 0 else f"FLEX{i}"): names[L[:, i]] for i in range(6)})
    out["salary"] = p.Salary.to_numpy()[L].sum(axis=1)
    mean = p.short_name.map(slate.mean).fillna(0).to_numpy()[L]
    out["mean"] = mean[:, 0] * CAPTAIN + mean[:, 1:].sum(axis=1)
    return out


def dk_ids(slate: Slate, L: np.ndarray) -> list[list[int]]:
    ids = slate.prices.ID.to_numpy()
    return [[int(ids[r]) for r in row] for row in L]


def manifest(folder: Path) -> dict:
    try:
        return json.loads((Path(folder) / "run_manifest.json").read_text())
    except (OSError, ValueError):
        return {}
