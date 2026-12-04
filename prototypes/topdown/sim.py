"""Top-down joint simulation: team totals from analog games, then player allocation.

For each game and simulation:

1. Team totals. Pick one historical game (an "analog") among the K whose pregame means look most like this one
   (predicted margin and total), and take both teams' realized/predicted ratios for every team stat. This
   game's totals are its own means times those ratios. Because the whole two-team vector comes from one real
   game, the dependence between stats and between the two teams is copied from history (the crudest copula).
   The ratios are against pregame means, so they include this model's own mean error.
2. QB1 gets the analog's starter share of dropbacks (injuries, benchings and garbage time come with it).
3. Targets and carries go to the slotted players by Dirichlet-multinomial draws around their pregame shares.
4. Completions are drawn among the targets without replacement, weighted by catch rate; touchdowns among the
   completions (carries) by touchdown rate; team yards are split over receptions (carries) by gamma draws scaled
   by each player's yards per catch (carry). Player stats always add up to the team's.

Writes a run folder that nflsim.sim.joint_outcomes reads: raw_games/<week>_players.csv, raw_games/<week>.csv and
backtest_2025_results.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

import calibrate as cal
import data as d
import estimates as e
import team_layer as tl

SLOT_LIMITS = {"QB": 1, "RB": 3, "WR": 4, "TE": 3}
OTHER = "RB9"  # unslotted players; joint_outcomes counts it in team rushing totals and tracks nothing else
COUNT_STATS = ["pass_att", "completions", "pass_td", "ints", "sacks", "targets", "rush_att", "rush_td"]
ALPHA_GRID = [4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]


# ---------------------------------------------------------------- slots

def slots(roster, roles, teams):
    """Slot rows (game_id, team, slot, player_id, role columns) for every team-game in `teams`.

    Eligible: on the weekly roster as ACT and not listed Out. QB1 is the schedule's starter; RBs are ranked by
    pregame carry share, WRs and TEs by pregame target share."""
    keys = teams[["game_id", "team", "qb1"]]
    eligible = roster[roster.status.eq("ACT") & ~roster.report_status.eq("Out")]
    eligible = eligible.merge(keys[["game_id", "team"]], on=["game_id", "team"])
    role_columns = ["target_share", "carry_share", "catch_rate", "yards_per_rec", "td_per_target", "yards_per_carry", "td_per_carry"]
    rows = eligible[["game_id", "team", "player_id", "position"]].merge(
        roles[["game_id", "team", "player_id", *role_columns]], on=["game_id", "team", "player_id"], how="left")
    rows = rows[rows.position.isin(["RB", "WR", "TE"])]
    rows["_score"] = np.where(rows.position.eq("RB"), rows.carry_share, rows.target_share)
    rows = rows.sort_values(["game_id", "team", "position", "_score", "player_id"], ascending=[True, True, True, False, True])
    rows["rank"] = rows.groupby(["game_id", "team", "position"]).cumcount() + 1
    rows = rows[rows["rank"] <= rows.position.map(SLOT_LIMITS)]
    rows["slot"] = rows.position + rows["rank"].astype(str)
    qbs = keys.dropna(subset=["qb1"]).rename(columns={"qb1": "player_id"}).merge(
        roles[["game_id", "team", "player_id", *role_columns]], on=["game_id", "team", "player_id"], how="left")
    qbs = qbs.assign(position="QB", slot="QB1")
    out = pd.concat([qbs, rows.drop(columns=["_score", "rank"])], ignore_index=True)
    priors = roles.groupby("position")[role_columns].median()
    for column in role_columns:
        out[column] = out[column].fillna(out.position.map(priors[column]))
    return out.sort_values(["game_id", "team", "slot"]).reset_index(drop=True)


def share_vectors(team_slots, other_share, column):
    """Shares for the slots plus an 'other' bucket at the end, summing to 1."""
    shares = team_slots[column].to_numpy(float).clip(1e-4, None)
    shares = (1 - other_share) * shares / shares.sum()
    return np.append(shares, other_share)


# ---------------------------------------------------------------- fitted constants

def fit_constants(rows, teams, players, slot_rows, train):
    """Other-bucket shares, Dirichlet-multinomial concentrations and gamma shapes from training seasons only."""
    actual = players[["game_id", "team", "player_id", "targets", "carries"]]
    tagged = slot_rows.merge(actual, on=["game_id", "team", "player_id"], how="left").fillna({"targets": 0.0, "carries": 0.0})
    train_games = teams[teams.season.isin(train)][["game_id", "team", "targets", "rush_att"]]
    tagged = tagged.merge(train_games[["game_id", "team"]], on=["game_id", "team"])
    sums = tagged.groupby(["game_id", "team"]).agg(slot_targets=("targets", "sum"), slot_carries=("carries", "sum")).reset_index().merge(train_games, on=["game_id", "team"])
    other_targets = float(1 - sums.slot_targets.sum() / sums.targets.sum())
    other_carries = float(1 - sums.slot_carries.sum() / sums.rush_att.sum())
    alphas = {}
    for name, share_column, count_column, team_column, other in (
            ("targets", "target_share", "targets", "targets", other_targets),
            ("carries", "carry_share", "carries", "rush_att", other_carries)):
        loglik = np.zeros(len(ALPHA_GRID))
        for (game_id, team), group in tagged.groupby(["game_id", "team"]):
            if name == "targets":
                group = group[group.position.ne("QB")]
            p = share_vectors(group, other, share_column)
            x = np.append(group[count_column].to_numpy(float), 0.0)
            team_total = float(train_games.loc[(train_games.game_id == game_id) & (train_games.team == team), team_column].iat[0])
            x[-1] = max(team_total - x[:-1].sum(), 0.0)
            n = x.sum()
            for i, alpha in enumerate(ALPHA_GRID):
                a = alpha * p
                loglik[i] += gammaln(alpha) - gammaln(n + alpha) + np.sum(gammaln(x + a) - gammaln(a))
        alphas[name] = float(ALPHA_GRID[int(np.argmax(loglik))])
        alphas[f"{name}_loglik"] = dict(zip(map(str, ALPHA_GRID), loglik.round(1).tolist()))
    train_rows = rows[rows.season.isin(train)]
    catches = train_rows.loc[train_rows.cmp.eq(1), "recyds"].clip(lower=0.5)
    carries = train_rows.loc[train_rows.ratt.eq(1), "ryds"].clip(lower=0.5)
    return {"other_targets": other_targets, "other_carries": other_carries,
            "alpha_targets": alphas["targets"], "alpha_carries": alphas["carries"],
            "alpha_targets_loglik": alphas["targets_loglik"], "alpha_carries_loglik": alphas["carries_loglik"],
            "gamma_rec": float(catches.mean() ** 2 / catches.var()), "gamma_carry": float(carries.mean() ** 2 / carries.var())}


# ---------------------------------------------------------------- simulation helpers

def stochastic_round(x, rng):
    x = np.maximum(x, 0.0)
    floor = np.floor(x)
    return floor + (rng.random(x.shape) < (x - floor))


def expand(counts):
    """(S, n) event counts per player -> owner index per event (S, M) and a validity mask."""
    total = counts.sum(1)
    width = max(int(total.max()), 1)
    cumulative = counts.cumsum(1)
    j = np.arange(width)
    owner = (j[None, :, None] >= cumulative[:, None, :]).sum(2)
    return owner, j[None, :] < total[:, None]


def pick(owner, valid, weights, m, rng):
    """Choose m[s] valid events per row without replacement, with probability weights by owner."""
    w = np.append(weights, 1.0)[owner]
    keys = np.log(rng.random(owner.shape)) / np.maximum(w, 1e-9)
    keys[~valid] = -np.inf
    order = np.argsort(-keys, axis=1)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(owner.shape[1]), owner.shape), axis=1)
    return (rank < m[:, None]) & valid


def by_owner(values, owner, n):
    return np.stack([np.where(owner == i, values, 0).sum(1) for i in range(n)], axis=1)


def split_yards(selected, owner, scale, shape, total, rng):
    """Split each row's team yards over its selected events by gamma draws scaled by the owner's yards/event."""
    draws = rng.gamma(shape, np.append(scale, 1.0)[owner]) * selected
    weight = draws.sum(1, keepdims=True)
    share = np.divide(draws, weight, out=np.zeros_like(draws), where=weight > 0)
    return share * total[:, None]


def dirichlet_multinomial(total, shares, alpha, rng):
    """shares: (S, n) or (n,); alpha: scalar or (n,) concentration per player. Returns (S, n) counts.

    Each player's weight is Gamma(alpha_i p_i, 1/alpha_i): mean p_i and variance p_i / alpha_i, so a player's
    expected share stays p_i whatever the other players' concentrations (with one alpha this is a Dirichlet)."""
    shares = np.broadcast_to(shares, (len(total), shares.shape[-1]))
    alpha = np.broadcast_to(np.asarray(alpha, dtype=float), (shares.shape[-1],))
    p = rng.gamma(np.maximum(alpha * shares, 1e-6), 1.0 / alpha)
    p = p / p.sum(1, keepdims=True)
    return rng.multinomial(total.astype(np.int64), p)


# ---------------------------------------------------------------- one team in one game

def alpha_vector(slot_rows, constants, kind):
    """Concentration per player (slot-specific when fitted, else the pooled one) plus the pooled one for 'other'."""
    pooled = constants[f"alpha_{kind}"]
    by_slot = constants.get("slot_alpha", {}).get(kind, {})
    return np.append([by_slot.get(slot, pooled) for slot in slot_rows.slot], pooled)


def simulate_team(totals, qb_share, team_slots, constants, rng):
    """totals: dict of (S,) arrays of team stats; returns a dict slot -> dict of (S,) player stats."""
    S = len(qb_share)
    receivers = team_slots[team_slots.position.ne("QB")]
    target_p = share_vectors(receivers, constants["other_targets"], "target_share")
    targets = dirichlet_multinomial(totals["targets"], target_p, alpha_vector(receivers, constants, "targets"), rng)
    n_rec = len(receivers) + 1
    owner, valid = expand(targets)
    catch = receivers.catch_rate.to_numpy(float).clip(0.05, 0.95)
    catch = np.append(catch, 0.6)
    caught = pick(owner, valid, catch / (1 - catch), totals["completions"], rng)
    td_weight = np.append(receivers.td_per_target.to_numpy(float), 0.04) / catch
    receiving_td = pick(owner, caught, td_weight, totals["pass_td"], rng)
    ypr = np.append(receivers.yards_per_rec.to_numpy(float), 10.0).clip(3, None)
    yards = split_yards(caught, owner, ypr, constants["gamma_rec"], totals["pass_yds"], rng)
    receptions, rec_yards, rec_td = by_owner(caught, owner, n_rec), by_owner(yards, owner, n_rec), by_owner(receiving_td, owner, n_rec)

    # Carries: QB1's share runs only while he plays; the backup's share goes to the other bucket.
    has_qb = team_slots.position.eq("QB").any()
    rushers = pd.concat([team_slots[team_slots.position.eq("QB")], receivers])
    base = share_vectors(rushers, constants["other_carries"], "carry_share")
    carry_p = np.broadcast_to(base, (S, len(base))).copy()
    if has_qb:
        carry_p[:, -1] += carry_p[:, 0] * (1 - qb_share)
        carry_p[:, 0] *= qb_share
    carries = dirichlet_multinomial(totals["rush_att"], carry_p, alpha_vector(rushers, constants, "carries"), rng)
    n_rush = len(rushers) + 1
    owner, valid = expand(carries)
    rush_td = pick(owner, valid, np.append(rushers.td_per_carry.to_numpy(float), 0.02).clip(1e-3, None), totals["rush_td"], rng)
    ypc = np.append(rushers.yards_per_carry.to_numpy(float), 4.0).clip(1, None)
    yards = split_yards(valid, owner, ypc, constants["gamma_carry"], totals["rush_yds"], rng)
    rush_attempts, rush_yards, rush_tds = carries, by_owner(yards, owner, n_rush), by_owner(rush_td, owner, n_rush)

    out = {}
    zero = np.zeros(S)
    for i, row in enumerate(rushers.itertuples()):
        out[row.slot] = {"player_id": row.player_id, "rushing_attempts": rush_attempts[:, i], "rushing_yards": rush_yards[:, i], "rushing_touchdowns": rush_tds[:, i]}
    for i, row in enumerate(receivers.itertuples()):
        out[row.slot].update({"receptions": receptions[:, i], "receiving_yards": rec_yards[:, i], "receiving_touchdowns": rec_td[:, i]})
    out[OTHER] = {"player_id": "other", "rushing_attempts": rush_attempts[:, -1], "rushing_yards": rush_yards[:, -1], "rushing_touchdowns": rush_tds[:, -1],
                  "receptions": receptions[:, -1], "receiving_yards": rec_yards[:, -1], "receiving_touchdowns": rec_td[:, -1]}
    if has_qb:
        attempts = rng.binomial(totals["pass_att"].astype(np.int64), qb_share)
        completions = rng.binomial(totals["completions"].astype(np.int64), qb_share)
        per_completion = np.divide(totals["pass_yds"], totals["completions"], out=np.zeros(S), where=totals["completions"] > 0)
        out["QB1"].update({"pass_attempts": attempts, "completions": completions, "passing_yards": completions * per_completion,
                           "passing_touchdowns": rng.binomial(totals["pass_td"].astype(np.int64), qb_share),
                           "interceptions": rng.binomial(totals["ints"].astype(np.int64), qb_share),
                           "sacks": rng.binomial(totals["sacks"].astype(np.int64), qb_share)})
        # The backup's passing goes on the untracked row, so team passing totals can be rebuilt from player rows.
        qb = out["QB1"]
        out[OTHER].update({"pass_attempts": totals["pass_att"] - qb["pass_attempts"], "completions": totals["completions"] - qb["completions"],
                           "passing_yards": totals["pass_yds"] - qb["passing_yards"], "passing_touchdowns": totals["pass_td"] - qb["passing_touchdowns"],
                           "interceptions": totals["ints"] - qb["interceptions"], "sacks": totals["sacks"] - qb["sacks"]})
    for stats in out.values():
        for name in ("receptions", "receiving_yards", "receiving_touchdowns", "pass_attempts", "completions", "passing_yards",
                     "passing_touchdowns", "interceptions", "sacks"):
            stats.setdefault(name, zero)
    return out


def team_totals(mu, ratio, rng):
    """mu: dict stat -> scalar; ratio: dict stat -> (S,) realized/predicted ratios from the analogs."""
    totals = {stat: mu[stat] * ratio[stat] for stat in d.TEAM_STATS}
    for stat in COUNT_STATS:
        totals[stat] = stochastic_round(totals[stat], rng)
    totals["points"] = np.round(np.maximum(totals["points"], 0.0))
    totals["targets"] = np.minimum(totals["targets"], totals["pass_att"])
    totals["completions"] = np.minimum(totals["completions"], totals["targets"])
    totals["pass_td"] = np.minimum(totals["pass_td"], totals["completions"])
    totals["ints"] = np.minimum(totals["ints"], totals["pass_att"] - totals["completions"])
    totals["rush_td"] = np.minimum(totals["rush_td"], totals["rush_att"])
    totals["pass_yds"] = np.where(totals["completions"] > 0, totals["pass_yds"], 0.0)
    totals["rush_yds"] = np.where(totals["rush_att"] > 0, totals["rush_yds"], 0.0)
    return totals


# ---------------------------------------------------------------- driver

def game_table(means):
    """One row per game with home_/away_ columns of stats, means and the starter share."""
    columns = [*d.TEAM_STATS, *[f"mu_{s}" for s in d.TEAM_STATS], "qb1_share"]
    home = means[means.home.eq(1)].set_index("game_id")
    away = means[means.home.eq(0)].set_index("game_id")
    games = home[["season", "week", "team"]].rename(columns={"team": "home_team"}).join(away[["team"]].rename(columns={"team": "away_team"}), how="inner")
    games = games.join(home[columns].add_prefix("home_")).join(away[columns].add_prefix("away_"))
    return games.reset_index()


def analog_features(games):
    margin = games.home_mu_points - games.away_mu_points
    total = games.home_mu_points + games.away_mu_points
    return np.column_stack([margin / 7.0, total / 10.0])


def run(data_dir, season, weeks, sims, out_dir, k_analogs=250, seed=0, first_history=2017, overrides=None,
        allocation="pooled", team_layer="analog", factors=3):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    seasons = range(first_history - 1, season + 1)
    rows = d.plays(d.load_pbp(data_dir, seasons))
    schedule = d.schedule(data_dir, seasons)
    teams = d.team_games(rows, schedule).sort_values(["season", "week", "game_id", "home"]).reset_index(drop=True)
    roster = d.rosters(data_dir, seasons, schedule)
    players = d.player_games(rows, roster, teams)
    train_seasons = [s for s in range(first_history, season)]
    means = e.regression_means(teams, teams.season.isin(train_seasons))
    roles = e.player_roles(players, players.season.isin(train_seasons))
    fit_teams = teams[teams.season.isin(train_seasons[-3:])]
    fit_slots = slots(roster, roles, fit_teams)
    constants = fit_constants(rows, teams, players, fit_slots, train_seasons[-3:])
    if allocation == "slot":
        tagged = cal.tagged_slots(fit_slots, players, teams, constants["other_targets"], constants["other_carries"])
        constants["slot_alpha"] = cal.slot_concentrations(tagged)
        constants["gamma_rec"], constants["gamma_rec_grid"] = cal.yards_shape(tagged, "rec", ["WR1", "WR2", "TE1", "RB1"])
        constants["gamma_carry"], constants["gamma_carry_grid"] = cal.yards_shape(tagged, "carry", ["RB1", "QB1"])
    for key, factor in (overrides or {}).items():  # multiplies a fitted constant, for sensitivity tests
        constants[key] = constants[key] * factor

    games = game_table(means)
    games = games[games.season >= first_history].reset_index(drop=True)
    targets = games[(games.season == season) & games.week.isin(weeks)]
    test_teams = teams[teams.game_id.isin(targets.game_id)]
    test_slots = slots(roster, roles, test_teams)
    rng = np.random.default_rng(seed)
    raw = out_dir / "raw_games"
    raw.mkdir(parents=True, exist_ok=True)
    features = analog_features(games)
    ratios = tl.ratio_matrix(games)
    layer = None
    if team_layer != "analog":
        train_rows = np.flatnonzero((games.season < season).to_numpy())
        layer = tl.GaussianLayer(ratios[train_rows], factors=None if team_layer == "copula" else factors, seed=seed)
        constants["team_layer"] = {"kind": team_layer, "factors": None if team_layer == "copula" else factors,
                                   "explained": layer.explained}
    results = []
    for week, week_games in targets.groupby("week"):
        player_frames, score_frames = [], []
        pool = ((games.season < season) | ((games.season == season) & (games.week < week))).to_numpy()
        pool_index = np.flatnonzero(pool)
        for game in week_games.itertuples():
            here = features[game.Index]
            distance = np.sqrt(((features[pool_index] - here) ** 2).sum(1))
            nearest = pool_index[np.argsort(distance)[:k_analogs]]
            if layer is None:
                draw = ratios[rng.choice(nearest, size=sims)]
            else:
                draw = layer.sample(ratios[nearest], sims, rng)
            sampled = dict(zip(tl.COLUMNS, draw.T))
            simulation = np.arange(sims)
            side_points = {}
            for side in ("home", "away"):
                mu = {stat: getattr(game, f"{side}_mu_{stat}") for stat in d.TEAM_STATS}
                ratio = {stat: sampled[f"{side}_{stat}"] for stat in d.TEAM_STATS}
                totals = team_totals(mu, ratio, rng)
                side_points[side] = totals["points"]
                team = getattr(game, f"{side}_team")
                team_slots = test_slots[(test_slots.game_id == game.game_id) & (test_slots.team == team)]
                stats = simulate_team(totals, sampled[f"{side}_qb1_share"], team_slots, constants, rng)
                for slot, values in stats.items():
                    frame = pd.DataFrame({k: v for k, v in values.items() if k != "player_id"})
                    frame.insert(0, "player_id", values["player_id"])
                    frame.insert(0, "position", slot)
                    frame.insert(0, "simulation", simulation)
                    frame.insert(0, "team", team)
                    frame.insert(0, "game_id", game.game_id)
                    player_frames.append(frame)
            score_frames.append(pd.DataFrame({"game_id": game.game_id, "simulation": simulation, "home_team": game.home_team,
                                              "home": side_points["home"], "away_team": game.away_team, "away": side_points["away"]}))
            results.append({"game_id": game.game_id, "home_team": game.home_team, "away_team": game.away_team,
                            "actual_home_score": game.home_points, "actual_away_score": game.away_points,
                            "sim_home_win": float(np.mean((side_points["home"] > side_points["away"]) + 0.5 * (side_points["home"] == side_points["away"])))})
        name = f"{season}_w{week:02d}"
        pd.concat(player_frames, ignore_index=True).round(2).to_csv(raw / f"{name}_players.csv", index=False)
        pd.concat(score_frames, ignore_index=True).to_csv(raw / f"{name}.csv", index=False)
    pd.DataFrame(results).to_csv(out_dir / "backtest_2025_results.csv", index=False)
    (out_dir / "constants.json").write_text(json.dumps({"season": season, "weeks": list(map(int, weeks)), "sims": sims, "k_analogs": k_analogs, "overrides": overrides or {},
                                                          "allocation": allocation, **constants}, indent=1))
    return constants


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--weeks", default="1-18", help="e.g. 1-7")
    parser.add_argument("--sims", type=int, default=1000)
    parser.add_argument("--analogs", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", action="append", default=[], help="constant=factor, e.g. alpha_targets=2 (sensitivity tests)")
    parser.add_argument("--allocation", choices=["pooled", "slot"], default="pooled",
                        help="pooled: one Dirichlet concentration and moment-fit gamma shapes; slot: per-slot concentrations and calibrated yards noise")
    parser.add_argument("--team-layer", choices=["analog", "copula", "factor"], default="analog",
                        help="analog: copy a nearby game's ratios; copula/factor: Gaussian dependence (full or low-rank) on the nearby games' marginals")
    parser.add_argument("--factors", type=int, default=3)
    args = parser.parse_args()
    overrides = {key: float(value) for key, value in (item.split("=") for item in args.scale)}
    first, last = (int(x) for x in args.weeks.split("-")) if "-" in args.weeks else (int(args.weeks),) * 2
    constants = run(args.data, args.season, range(first, last + 1), args.sims, args.output, args.analogs, args.seed, overrides=overrides,
                    allocation=args.allocation, team_layer=args.team_layer, factors=args.factors)
    print(json.dumps({k: v for k, v in constants.items() if not k.endswith(("loglik", "grid"))}, indent=1))


if __name__ == "__main__":
    main()
