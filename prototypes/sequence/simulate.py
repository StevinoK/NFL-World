"""Simulate whole games with the trained sequence model and write a joint_outcomes run folder.

All simulations of a week's games run as one batch. At each step the model draws the next event for every
unfinished simulation (type, who, whether QB1 threw, result, yards, clock used) and a fixed rule set moves the
game on: downs and distance, scores, possession changes, kickoffs, halftime and overtime. Things the model does
not draw are rules: kickoff starts (last season's empirical distribution), kick return TDs, extra points, the
spot after a missed field goal, the punt touchback and safeties.

Masks keep draws legal: absent slots cannot get the ball, results must fit the type, yards cannot pass the goal
line, and QB1 cannot pass when he is not active.

Output rows: one per active slot (QB1, RB1-3, WR1-4, TE1-3) per team and simulation, plus "RB9" for everyone
else (backups, untracked receivers and rushers, and a backup QB's passing), as the top-down prototype writes.

    python simulate.py --data <build output> --model <model dir> --season 2025 --weeks 1-18 --output <run dir>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from build import CLOCK_BIN, CLOCK_BINS, RESULTS, SLOTS, TYPES, YARDS_MIN
from model import STATE_DIM, N_RES, N_WHO, N_YARDS, QB_TYPES, RESULT_TYPES, SCRIMMAGE, START_RES, START_TYPE, START_WHO, TEAM_DIM, WHO_TYPES, Net

STATS = ["rushing_attempts", "rushing_yards", "rushing_touchdowns", "pass_attempts", "completions", "passing_yards",
         "passing_touchdowns", "interceptions", "sacks", "receptions", "receiving_yards", "receiving_touchdowns"]
RA, RY, RT, PA, CM, PY, PT, IN, SK, RC, RCY, RCT = range(len(STATS))
OTHER_ROW, ROWS = len(SLOTS), len(SLOTS) + 1
NONE_WHO = len(SLOTS) + 1
T = {t: i for i, t in enumerate(TYPES)}
R = {r: i for i, r in enumerate(RESULTS)}
EXTRA_POINT = 0.94
MAX_EVENTS = 260


def torch_state(home, down, togo, yardline, clock, half, ot, score_diff):
    half_left = torch.where(ot == 1, clock, torch.where(half == 1, clock, clock - 1800.0))
    down_hot = torch.nn.functional.one_hot((down.clamp(1, 4) - 1).long(), 4).float()
    return torch.column_stack([home, down_hot, togo.clamp(max=20) / 10, yardline / 100, clock / 3600, half_left / 1800,
                               half, ot, (score_diff / 14).clamp(-3, 3)]).float()


def pick(probs, mask=None, generator=None):
    """One categorical draw per row: argmax of p / Exp(1) (the exponential race, no logs needed)."""
    if mask is not None:
        probs = probs * mask
    race = torch.empty_like(probs).exponential_(generator=generator)
    return torch.argmax(probs / race, dim=-1)


class Fast:
    """The trained net rearranged for sampling: every first-layer weight on a categorical input becomes a lookup
    table, and the team context's contribution is computed once per game and offense. Same function as Net."""

    def __init__(self, net, ctx, latent=None):
        """ctx: (rows, 2, ctx_dim) for [home, away]; latent: (rows, 2, k) or None."""
        self.net = net
        hidden, cd = net.gru.hidden_size, ctx.shape[-1]
        w, b = net.inp[0].weight, net.inp[0].bias
        at = cd + TEAM_DIM + STATE_DIM
        offense = ctx @ w[:, :cd].T + b
        defense = ctx[..., :TEAM_DIM] @ w[:, cd:cd + TEAM_DIM].T
        if net.latent:
            k = net.latent
            offense = offense + latent @ w[:, at + 43:at + 43 + k].T
            defense = defense + latent @ w[:, at + 43 + k:at + 43 + 2 * k].T
        self.team = torch.stack([offense[:, 0] + defense[:, 1], offense[:, 1] + defense[:, 0]], 1)   # (rows, 2 offenses, H)
        self.w_state = w[:, cd + TEAM_DIM:at].T
        self.prev_type = net.prev_type.weight @ w[:, at:at + 16].T
        self.prev_who = net.prev_who.weight @ w[:, at + 16:at + 32].T
        self.prev_res = net.prev_res.weight @ w[:, at + 32:at + 40].T
        self.w_prev = w[:, at + 40:at + 43].T
        base = 2 * hidden
        heads = [net.type_head, net.who_head, net.qb_head, net.res_head, net.yards_head, net.clock_head]
        self.w_z = torch.cat([hd[0].weight[:, :base] for hd in heads]).T
        self.b_z = torch.cat([hd[0].bias for hd in heads])
        self.out = [hd[3] for hd in heads]
        e = lambda head, embedding, lo: embedding.weight @ head[0].weight[:, base + lo:base + lo + embedding.weight.shape[1]].T
        self.tables = {"who": [e(net.who_head, net.cur_type, 0)], "qb": [e(net.qb_head, net.cur_type, 0)],
                       "res": [e(net.res_head, net.cur_type, 0), e(net.res_head, net.cur_who, 16)],
                       "yards": [e(net.yards_head, net.cur_type, 0), e(net.yards_head, net.cur_who, 16), e(net.yards_head, net.cur_res, 32)],
                       "clock": [e(net.clock_head, net.cur_type, 0), e(net.clock_head, net.cur_res, 16)]}
        self.hidden = hidden

    def encode(self, game, offense, state, prev_int, prev_float, h):
        x = self.team[game, offense] + state @ self.w_state + self.prev_type[prev_int[:, 0]] + self.prev_who[prev_int[:, 1]] + \
            self.prev_res[prev_int[:, 2]] + prev_float @ self.w_prev
        u = self.net.inp[3](torch.nn.functional.gelu(x))
        out, h = self.net.gru(u[:, None], h)
        z = torch.cat([out[:, 0], u], -1)
        return (z @ self.w_z + self.b_z).split(self.hidden, -1), h

    def head(self, i, name, pre, *codes):
        x = pre[i]
        if name:
            for table, code in zip(self.tables[name], codes):
                x = x + table[code]
        return torch.softmax(self.out[i](torch.nn.functional.gelu(x)), -1)


def valid_results(events):
    table = pd.crosstab(events.type, events.result).reindex(index=range(len(TYPES)), columns=range(N_RES), fill_value=0)
    return torch.from_numpy(table.to_numpy() > 0)


@torch.inference_mode()
def simulate(net, ctx, present, sims, starts, kick_td, valid, seed, noise_sd=None, latent_scale=1.0):
    """ctx: (G, 2, ctx_dim) for [home, away]; present: (G, 2, 11) bool. Returns scores (G, sims, 2), stats
    (G, sims, 2, ROWS, len(STATS)) and diagnostics."""
    gen = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.rand(shape, generator=gen)
    G = ctx.shape[0]
    n = G * sims
    game = torch.arange(n) // sims
    hidden = net.gru.hidden_size
    h = torch.zeros(1, n, hidden)
    off = torch.zeros(n, dtype=torch.long)
    down, togo, yl = torch.ones(n), torch.full((n,), 10.0), torch.full((n,), 75.0)
    clock, half, ot = torch.full((n,), 3600.0), torch.zeros(n), torch.zeros(n)
    score = torch.zeros(n, 2)
    done = torch.zeros(n, dtype=torch.bool)
    prev = torch.zeros(n, 5)
    prev[:, 0], prev[:, 1], prev[:, 2] = START_TYPE, START_WHO, START_RES
    prev_off = torch.full((n,), -1, dtype=torch.long)
    events = torch.zeros(n)
    ot_changes = torch.zeros(n)
    stats = torch.zeros(n, 2, ROWS, len(STATS))
    starts = torch.as_tensor(starts, dtype=torch.float32)
    absent_qb = ~present[:, :, 0]
    # Pregame uncertainty: each simulation perturbs both teams' context once (noise_sd per feature; zero for flags
    # and absent slots), so game-level variation does not come from play-level randomness alone.
    rows = ctx[game]
    if noise_sd is not None:
        rows = rows + torch.randn(rows.shape, generator=gen) * noise_sd * (rows != 0).float()
    # Latent game effects: one prior draw per team and simulation, held for the whole game.
    latent = torch.randn(n, 2, net.latent, generator=gen) * latent_scale if net.latent else None
    fast = Fast(net, rows, latent)
    sim_row = torch.arange(n)

    def kickoff(rows, receiver):
        """Receiver gets the ball at a drawn start; a return TD scores and kicks back once."""
        off[rows] = receiver
        down[rows], togo[rows] = 1.0, 10.0
        yl[rows] = starts[torch.randint(len(starts), (len(rows),), generator=gen)]
        td = rand(len(rows)) < kick_td
        if td.any():
            r, rec = rows[td], receiver[td]
            score[r, rec] += 6 + (rand(len(r)) < EXTRA_POINT).float()
            off[r] = 1 - rec
            yl[r] = starts[torch.randint(len(starts), (len(r),), generator=gen)]
        togo[rows] = torch.minimum(togo[rows], yl[rows])

    opening = (rand(n) < 0.5).long()
    kickoff(torch.arange(n), opening)

    while not bool(done.all()):
        idx = torch.nonzero(~done).squeeze(1)
        o_all = off
        st = torch_state((o_all == 0).float(), down, togo, yl, clock, half, ot, score.gather(1, o_all[:, None])[:, 0] - score.gather(1, 1 - o_all[:, None])[:, 0])
        same = (o_all == prev_off).float()
        pre, h = fast.encode(sim_row, o_all, st, prev[:, :3].long(), torch.column_stack([prev[:, 3], same, prev[:, 4]]), h)
        pre = [part[idx] for part in pre]
        o, g = off[idx], game[idx]
        kind = pick(fast.head(0, None, pre), generator=gen)
        # Who: only active slots, other or none.
        who_mask = torch.ones(len(idx), N_WHO, dtype=torch.bool)
        who_mask[:, :len(SLOTS)] = present[g, o]
        who = pick(fast.head(1, "who", pre, kind), who_mask, gen)
        who = torch.where(torch.isin(kind, torch.tensor(WHO_TYPES)), who, torch.full_like(who, NONE_WHO))
        qb_mask = torch.ones(len(idx), 2, dtype=torch.bool)
        qb_mask[:, 1] = ~absent_qb[g, o]
        qb = pick(fast.head(2, "qb", pre, kind), qb_mask, gen)
        qb = torch.where(torch.isin(kind, torch.tensor(QB_TYPES)), qb, torch.zeros_like(qb))
        res_mask = valid[kind].clone()
        res_mask[:, R["complete"]] &= who != NONE_WHO
        res = pick(fast.head(3, "res", pre, kind, who), res_mask, gen)
        res = torch.where(torch.isin(kind, torch.tensor(RESULT_TYPES)), res,
                          torch.where(kind == T["spike"], torch.full_like(res, R["incomplete"]), torch.full_like(res, R["none"])))
        y_line = yl[idx]
        yard_values = torch.arange(N_YARDS) + YARDS_MIN
        # The model's mass at or beyond the goal line is a touchdown (censored at the yardline, as in training).
        probs = fast.head(4, "yards", pre, kind, who, res)
        goal = (y_line.long() - YARDS_MIN).clamp(0, N_YARDS - 1)[:, None]
        tail = probs.flip(-1).cumsum(-1).flip(-1).gather(1, goal)
        scrimmage = torch.isin(kind, torch.tensor(SCRIMMAGE))[:, None]
        probs = probs.scatter(1, goal, torch.where(scrimmage, tail, probs.gather(1, goal)))
        yards = pick(probs, yard_values[None, :] <= y_line[:, None], gen).float() + YARDS_MIN
        has_yards = torch.isin(kind, torch.tensor([T["run"], T["scramble"], T["kneel"], T["sack"], T["penalty"], T["punt"]])) | \
            ((kind == T["pass"]) & (res == R["complete"]))
        yards = torch.where(has_yards, yards, torch.zeros_like(yards))
        cbin = pick(fast.head(5, "clock", pre, kind, res), generator=gen)
        seconds = torch.where(cbin == CLOCK_BINS - 1, 60 + 60 * rand(len(idx)), cbin * CLOCK_BIN + CLOCK_BIN * rand(len(idx)))

        # Box score.
        new_yl = y_line - yards
        rushing = torch.isin(kind, torch.tensor([T["run"], T["scramble"], T["kneel"]]))
        passing = kind == T["pass"]
        complete = passing & (res == R["complete"])
        scrimmage_td = (rushing & (res == R["none"]) | complete) & (new_yl <= 0)
        carrier_row = who.clamp(max=OTHER_ROW)
        passer_row = torch.where(qb == 1, torch.zeros_like(qb), torch.full_like(qb, OTHER_ROW))
        s = stats.view(n, 2 * ROWS * len(STATS))

        def add(mask, row, column, value):
            if mask.any():
                flat = (o[mask] * ROWS + row[mask]) * len(STATS) + column
                s[idx[mask], flat] += value[mask] if torch.is_tensor(value) else value
        add(rushing, carrier_row, RA, 1.0)
        add(rushing, carrier_row, RY, yards)
        add(rushing & scrimmage_td, carrier_row, RT, 1.0)
        add(passing | (kind == T["spike"]), passer_row, PA, 1.0)
        add(complete, passer_row, CM, 1.0)
        add(complete, passer_row, PY, yards)
        add(complete & scrimmage_td, passer_row, PT, 1.0)
        add(complete, carrier_row, RC, 1.0)
        add(complete, carrier_row, RCY, yards)
        add(complete & scrimmage_td, carrier_row, RCT, 1.0)
        add(passing & torch.isin(res, torch.tensor([R["interception"], R["interception_td"]])), passer_row, IN, 1.0)
        add(kind == T["sack"], passer_row, SK, 1.0)

        # Game state.
        defense_td = torch.isin(res, torch.tensor([R["interception_td"], R["fumble_td"], R["return_td"]]))
        fg_made, fg_missed = res == R["fg_made"], res == R["fg_missed"]
        punt = (kind == T["punt"]) & ~defense_td
        turnover = torch.isin(res, torch.tensor([R["interception"], R["fumble_lost"]]))
        safety = has_yards & ~torch.isin(kind, torch.tensor([T["punt"], T["penalty"]])) & (new_yl >= 100) & ~defense_td
        xp = (rand(len(idx)) < EXTRA_POINT).float()
        score[idx, o] += torch.where(scrimmage_td, 6 + xp, torch.zeros_like(xp)) + 3 * fg_made.float()
        score[idx, 1 - o] += torch.where(defense_td, 6 + xp, torch.zeros_like(xp)) + 2 * safety.float()
        scored = scrimmage_td | defense_td | fg_made | safety

        nd, nt, ny = down[idx].clone(), togo[idx].clone(), new_yl.clamp(1, 99)
        gained = yards >= togo[idx]
        penalty = kind == T["penalty"]
        nd = torch.where(gained, torch.ones_like(nd), torch.where(penalty, nd, nd + 1))
        nt = torch.where(gained, torch.full_like(nt, 10.0), (nt - yards).clamp(min=1))
        nt = torch.minimum(nt, ny)
        downs = (nd > 4) & ~scored & ~punt & ~turnover & ~fg_missed
        change = punt | turnover | fg_missed | downs
        # Spot for the new offense after a change without a score.
        punt_spot = torch.where(new_yl <= 0, torch.full_like(new_yl, 80.0), 100 - new_yl)
        miss_spot = torch.where(y_line + 7 <= 20, torch.full_like(y_line, 80.0), 100 - (y_line + 7))
        turn_spot = torch.where(new_yl <= 0, torch.full_like(new_yl, 80.0), 100 - new_yl)
        spot = torch.where(punt, punt_spot, torch.where(fg_missed, miss_spot, turn_spot)).clamp(1, 99)
        down[idx] = torch.where(change, torch.ones_like(nd), nd)
        yl[idx] = torch.where(change, spot, ny)
        togo[idx] = torch.where(change, torch.minimum(torch.full_like(spot, 10.0), spot), nt)
        off[idx] = torch.where(change, 1 - o, o)
        ot_changes[idx] += (ot[idx] == 1).float() * (change | scored).float()
        # Kickoffs after scores: the scoring team kicks (after a safety the team that gave it up free-kicks).
        kick_rows = idx[scored & ~safety]
        receiver = torch.where(defense_td, o, 1 - o)[scored & ~safety]
        if len(kick_rows):
            kickoff(kick_rows, receiver)
        if safety.any():
            r = idx[safety]
            off[r], down[r], togo[r], yl[r] = 1 - o[safety], 1.0, 10.0, 60.0

        prev[idx, 0], prev[idx, 1], prev[idx, 2] = kind.float(), who.float(), res.float()
        prev[idx, 3], prev[idx, 4] = yards / 20, cbin.float() / 16
        prev_off[idx] = o
        events[idx] += 1

        # Overtime: a score ends it unless it is a field goal on the first possession, or the score is tied.
        in_ot = ot[idx] == 1
        ot_end = in_ot & scored & ~(fg_made & (ot_changes[idx] <= 1)) & (score[idx, 0] != score[idx, 1])
        done[idx[ot_end]] = True
        # Clock.
        before = clock[idx]
        after = before - seconds
        clock[idx] = after
        halftime = (half[idx] == 0) & (after <= 1800)
        if halftime.any():
            r = idx[halftime]
            clock[r], half[r] = 1800.0, 1.0
            kickoff(r, 1 - opening[r])
        end = (half[idx] == 1) & ~halftime & (after <= 0)
        regulation_end = end & ~in_ot
        tied = score[idx, 0] == score[idx, 1]
        to_ot = regulation_end & tied & ~done[idx]
        done[idx[end & ~to_ot]] = True
        if to_ot.any():
            r = idx[to_ot]
            ot[r], clock[r] = 1.0, 600.0
            kickoff(r, (rand(len(r)) < 0.5).long())
        done[idx[events[idx] >= MAX_EVENTS]] = True
    diagnostics = {"events_mean": float(events.mean()), "events_max_share": float((events >= MAX_EVENTS).float().mean()),
                   "ot_share": float(ot.mean()), "tie_share": float((score[:, 0] == score[:, 1]).float().mean())}
    return score.view(G, sims, 2), stats.view(G, sims, 2, ROWS, len(STATS)), diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--weeks", default="1-18")
    parser.add_argument("--sims", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--context-noise", type=float, default=0.0,
                        help="per-simulation context noise, in units of each feature's SD across training team-games")
    args = parser.parse_args()
    lo, hi = map(int, args.weeks.split("-"))
    torch.set_num_threads(4)
    meta = json.loads((args.model / "meta.json").read_text())
    net = Net(meta["ctx_dim"], meta["hidden"], latent=meta.get("latent", 0))
    net.load_state_dict(torch.load(args.model / "net.pt"))
    net.eval()
    events = pd.read_parquet(args.data / "events.parquet", columns=["season", "type", "result"])
    valid = valid_results(events[events.season < args.season])
    context = pd.read_parquet(args.data / "context.parquet").set_index(["game_id", "team"])
    columns = [c for c in context.columns]
    noise_sd = None
    if args.context_noise > 0:
        train = context[context.index.get_level_values("game_id").str[:4].astype(int) < args.season]
        sd = train[columns].where(train[columns] != 0).std().fillna(0.0)
        sd[[c for c in columns if c.endswith("_present")]] = 0.0
        noise_sd = torch.tensor(args.context_noise * sd.to_numpy(), dtype=torch.float32)
    slots = pd.read_parquet(args.data / "slots.parquet")
    teams = pd.read_parquet(args.data / "teams.parquet")
    starts = pd.read_parquet(args.data / "kickoff_starts.parquet")
    starts = starts[starts.season == args.season - 1].start.to_numpy()
    kick_td = pd.read_parquet(args.data / "kickoff_td.parquet").set_index("season").kick_return_td.get(args.season - 1, 0.0)
    games = teams[(teams.season == args.season) & teams.week.between(lo, hi) & teams.home.eq(1)]
    games = games.merge(teams[["game_id", "team", "points"]].rename(columns={"team": "away_team", "points": "away_points"}), on="game_id")
    games = games[games.team != games.away_team].rename(columns={"team": "home_team", "points": "home_points"})
    raw = args.output / "raw_games"
    raw.mkdir(parents=True, exist_ok=True)
    results, diagnostics = [], []
    for week, week_games in games.groupby("week"):
        started = time.time()
        week_games = week_games.reset_index(drop=True)
        keys = [(gid, t) for gid, h, a in zip(week_games.game_id, week_games.home_team, week_games.away_team) for t in (h, a)]
        block = context.loc[keys, columns].to_numpy(np.float32).reshape(len(week_games), 2, -1)
        present = context.loc[keys, [f"{s}_present" for s in SLOTS]].to_numpy().reshape(len(week_games), 2, -1) > 0.5
        score, stats, diag = simulate(net, torch.from_numpy(block), torch.from_numpy(present), args.sims, starts, kick_td, valid,
                                      args.seed + int(week), noise_sd)
        score, stats = score.numpy(), stats.numpy()
        player_frames, score_frames = [], []
        simulation = np.arange(args.sims)
        for i, game in week_games.iterrows():
            for side, team in enumerate((game.home_team, game.away_team)):
                ids = slots[(slots.game_id == game.game_id) & (slots.team == team)].set_index("slot").player_id
                for row, slot in enumerate([*SLOTS, "RB9"]):
                    if slot != "RB9" and not present[i, side, row]:
                        continue
                    frame = pd.DataFrame(stats[i, :, side, row], columns=STATS)
                    frame.insert(0, "player_id", ids.get(slot, "other") if slot != "RB9" else "other")
                    frame.insert(0, "position", slot)
                    frame.insert(0, "simulation", simulation)
                    frame.insert(0, "team", team)
                    frame.insert(0, "game_id", game.game_id)
                    player_frames.append(frame)
            home, away = score[i, :, 0], score[i, :, 1]
            score_frames.append(pd.DataFrame({"game_id": game.game_id, "simulation": simulation, "home_team": game.home_team,
                                              "home": home, "away_team": game.away_team, "away": away}))
            results.append({"game_id": game.game_id, "home_team": game.home_team, "away_team": game.away_team,
                            "actual_home_score": game.home_points, "actual_away_score": game.away_points,
                            "sim_home_win": float(np.mean((home > away) + 0.5 * (home == away)))})
        name = f"{args.season}_w{week:02d}"
        pd.concat(player_frames, ignore_index=True).round(2).to_csv(raw / f"{name}_players.csv", index=False)
        pd.concat(score_frames, ignore_index=True).to_csv(raw / f"{name}.csv", index=False)
        diagnostics.append({"week": int(week), "games": len(week_games), "seconds": round(time.time() - started), **diag,
                            "points_mean": float(score.mean()), "points_sd": float(score.std()),
                            "home_away_corr": float(np.mean([np.corrcoef(score[i, :, 0], score[i, :, 1])[0, 1] for i in range(len(week_games))]))})
        print(diagnostics[-1], flush=True)
    pd.DataFrame(results).to_csv(args.output / "backtest_2025_results.csv", index=False)
    (args.output / "constants.json").write_text(json.dumps({"season": args.season, "weeks": [lo, hi], "sims": args.sims,
                                                             "model": str(args.model), "context_noise": args.context_noise, "kick_return_td": float(kick_td),
                                                             "diagnostics": diagnostics}, indent=1))


if __name__ == "__main__":
    main()
