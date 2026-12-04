"""Autoregressive play-sequence model: a GRU over each game's events with factorized heads.

Input at each event: the offense's pregame context (team means and strength, slot roles), the defense's team
context, the game state at the snap, and the previous event (whichever team had it). The GRU state carries the
whole game so far, so in-game dependence (a hot passing day, game script) is learned rather than added. Heads,
each conditioned on the parts drawn before it: type -> who -> QB1 threw -> result -> yards -> clock.

    python model.py --data <build output> --output <dir> [--epochs 15]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from build import CLOCK_BINS, RESULTS, SLOTS, TYPES, YARDS_MAX, YARDS_MIN

N_TYPE, N_WHO, N_RES, N_YARDS = len(TYPES), len(SLOTS) + 2, len(RESULTS), YARDS_MAX - YARDS_MIN + 1
START_TYPE, START_WHO, START_RES = N_TYPE, N_WHO, N_RES
STATE_DIM = 12
TEAM_DIM = 17
TRAIN_SEASONS, VALID_SEASONS = range(2013, 2024), [2024]
T = {t: i for i, t in enumerate(TYPES)}
WHO_TYPES = [T["run"], T["scramble"], T["kneel"], T["pass"]]
QB_TYPES = [T["pass"], T["sack"], T["spike"]]
SCRIMMAGE = [T["run"], T["scramble"], T["kneel"], T["pass"]]
RESULT_TYPES = [T["pass"], T["run"], T["scramble"], T["kneel"], T["sack"], T["fg"], T["punt"]]


def state_features(home, down, togo, yardline, clock, second_half, ot, score_diff):
    """(n, STATE_DIM) float32; arguments are numpy arrays."""
    half_left = np.where(ot == 1, clock, np.where(second_half == 1, clock, clock - 1800.0))
    down_hot = np.eye(4, dtype=np.float32)[np.clip(down, 1, 4).astype(int) - 1]
    return np.column_stack([home, down_hot, np.minimum(togo, 20) / 10, yardline / 100, clock / 3600, half_left / 1800,
                            second_half, ot, np.clip(score_diff / 14, -3, 3)]).astype(np.float32)


class Net(nn.Module):
    """latent > 0 adds a per-team-game latent effect (a variational random effect): each event also gets the
    offense's and the defense's latent vectors. In training an encoder infers them from the whole game; in
    simulation they are drawn from the N(0, I) prior, once per team and game."""

    def __init__(self, ctx_dim, hidden=256, dropout=0.1, latent=0):
        super().__init__()
        self.latent = latent
        self.prev_type, self.prev_who, self.prev_res = nn.Embedding(N_TYPE + 1, 16), nn.Embedding(N_WHO + 1, 16), nn.Embedding(N_RES + 1, 8)
        self.cur_type, self.cur_who, self.cur_res = nn.Embedding(N_TYPE, 16), nn.Embedding(N_WHO, 16), nn.Embedding(N_RES, 8)
        in_dim = ctx_dim + TEAM_DIM + STATE_DIM + 16 + 16 + 8 + 3 + 2 * latent
        if latent:
            self.enc_type, self.enc_who, self.enc_res = nn.Embedding(N_TYPE, 8), nn.Embedding(N_WHO, 8), nn.Embedding(N_RES, 8)
            self.enc_in = nn.Sequential(nn.Linear(ctx_dim + TEAM_DIM + STATE_DIM + 24 + 4, 128), nn.GELU())
            self.enc_gru = nn.GRU(128, 128, batch_first=True, bidirectional=True)
            self.enc_out = nn.Linear(4 * 128, 2 * latent)
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        base = 2 * hidden

        def head(extra, out):
            return nn.Sequential(nn.Linear(base + extra, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out))
        self.type_head = head(0, N_TYPE)
        self.who_head = head(16, N_WHO)
        self.qb_head = head(16, 2)
        self.res_head = head(32, N_RES)
        self.yards_head = head(40, N_YARDS)
        self.clock_head = head(24, CLOCK_BINS)

    def encode(self, ctx, dctx, state, prev, h=None, z_off=None, z_def=None):
        """prev: (..., 6) = prev type, who, result, yards/20, same offense, clock bin/16."""
        parts = [ctx, dctx, state, self.prev_type(prev[..., 0].long()), self.prev_who(prev[..., 1].long()),
                 self.prev_res(prev[..., 2].long()), prev[..., 3:6]]
        if self.latent:
            parts += [z_off, z_def]
        x = torch.cat(parts, -1)
        u = self.inp(x)
        out, h = self.gru(u, h)
        return torch.cat([out, u], -1), h

    def infer(self, b):
        """Posterior mean and log variance of each side's latent, (games, 2, latent), from the whole game."""
        outcome = torch.stack([b["yards"].float() + YARDS_MIN, b["clock"].float(), b["qb"].float(), b["censored"]], -1)
        outcome = outcome * torch.tensor([1 / 20, 1 / 16, 1.0, 1.0])
        outcome[..., 0] = outcome[..., 0] * b["has_yards"]
        e = self.enc_in(torch.cat([b["ctx"], b["dctx"], b["state"], self.enc_type(b["type"]), self.enc_who(b["who"]),
                                   self.enc_res(b["res"]), outcome], -1))
        lengths = b["mask"].sum(1).long()
        packed = nn.utils.rnn.pack_padded_sequence(e, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.enc_gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=e.shape[1])
        pooled = []
        for side in (0, 1):
            weight = (b["mask"] * (b["side"] == side).float()).unsqueeze(-1)
            pooled.append((out * weight).sum(1) / weight.sum(1).clamp(min=1))
        params = torch.stack([self.enc_out(torch.cat([pooled[0], pooled[1]], -1)), self.enc_out(torch.cat([pooled[1], pooled[0]], -1))], 1)
        mu, logvar = params.split(self.latent, -1)
        return mu, logvar.clamp(-8, 4)

    def heads(self, z, kind, who, qb, res):
        t, w, r = self.cur_type(kind), self.cur_who(who), self.cur_res(res)
        return {"type": self.type_head(z), "who": self.who_head(torch.cat([z, t], -1)), "qb": self.qb_head(torch.cat([z, t], -1)),
                "res": self.res_head(torch.cat([z, t, w], -1)), "yards": self.yards_head(torch.cat([z, t, w, r], -1)),
                "clock": self.clock_head(torch.cat([z, t, r], -1))}


def game_tensors(events, context):
    """Per game: dict of float/long arrays (inputs and targets)."""
    ctx = context.set_index(["game_id", "team"])
    player_columns = [c for c in context.columns if c not in ("game_id", "team")]
    team_columns = player_columns[:TEAM_DIM]
    games = []
    for game_id, ev in events.groupby("game_id", sort=False):
        teams = ev.offense.unique()
        if len(teams) != 2:
            continue
        defense = np.where(ev.offense.to_numpy() == teams[0], teams[1], teams[0])
        off = ctx.loc[list(zip([game_id] * len(ev), ev.offense))][player_columns].to_numpy(np.float32)
        dfn = ctx.loc[list(zip([game_id] * len(ev), defense))][team_columns].to_numpy(np.float32)
        state = state_features(ev.home.to_numpy(), ev.down.to_numpy(), ev.togo.to_numpy(), ev.yardline.to_numpy(), ev.clock.to_numpy(),
                               ev.second_half.to_numpy(), ev.ot.to_numpy(), ev.score_diff.to_numpy())
        same = np.r_[0, (ev.offense.to_numpy()[1:] == ev.offense.to_numpy()[:-1]).astype(np.float32)]
        prev = np.column_stack([np.r_[START_TYPE, ev.type.to_numpy()[:-1]], np.r_[START_WHO, ev.who.to_numpy()[:-1]],
                                np.r_[START_RES, ev.result.to_numpy()[:-1]], np.r_[0, ev.yards.to_numpy()[:-1]] / 20, same,
                                np.r_[0, ev.clock_bin.to_numpy()[:-1]] / 16]).astype(np.float32)
        games.append({"game_id": game_id, "season": int(ev.season.iat[0]), "side": (ev.offense.to_numpy() != teams[0]).astype(np.int64), "ctx": off, "dctx": dfn, "state": state, "prev": prev,
                      "type": ev.type.to_numpy(np.int64), "who": ev.who.to_numpy(np.int64), "qb": ev.qb1_threw.to_numpy(np.int64),
                      "res": ev.result.to_numpy(np.int64), "yards": (ev.yards.to_numpy() - YARDS_MIN).astype(np.int64),
                      "has_yards": ev.has_yards.to_numpy(np.float32), "clock": ev.clock_bin.to_numpy(np.int64),
                      "censored": (ev.has_yards.eq(1) & ev.yards.eq(ev.yardline) & ev.type.isin(SCRIMMAGE)).to_numpy(np.float32)})
    return games


def batch(games):
    n, length = len(games), max(len(g["type"]) for g in games)
    out = {}
    for key in ("ctx", "dctx", "state", "prev"):
        width = games[0][key].shape[1]
        array = np.zeros((n, length, width), np.float32)
        for i, g in enumerate(games):
            array[i, :len(g[key])] = g[key]
        out[key] = torch.from_numpy(array)
    for key in ("type", "who", "qb", "res", "yards", "clock", "has_yards", "censored", "side"):
        array = np.zeros((n, length), np.float32 if key in ("has_yards", "censored") else np.int64)
        for i, g in enumerate(games):
            array[i, :len(g[key])] = g[key]
        out[key] = torch.from_numpy(array)
    mask = np.zeros((n, length), np.float32)
    for i, g in enumerate(games):
        mask[i, :len(g["type"])] = 1
    out["mask"] = torch.from_numpy(mask)
    return out


def losses(net, b, beta=1.0):
    kl = None
    z_off = z_def = None
    if net.latent:
        mu, logvar = net.infer(b)
        sample = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        index = b["side"].unsqueeze(-1).expand(-1, -1, net.latent)
        z_off, z_def = sample.gather(1, index), sample.gather(1, 1 - index)
        kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum()
    z, _ = net.encode(b["ctx"], b["dctx"], b["state"], b["prev"], z_off=z_off, z_def=z_def)
    out = net.heads(z, b["type"], b["who"], b["qb"], b["res"])
    ce = nn.functional.cross_entropy
    mask, kind = b["mask"], b["type"]
    def masked(name, target, weight):
        values = ce(out[name].reshape(-1, out[name].shape[-1]), target.reshape(-1), reduction="none").reshape(target.shape)
        weight = weight * mask
        return (values * weight).sum() / weight.sum().clamp(min=1), weight.sum()
    # Yards to the goal line are censored: a TD means the gain was at least the yardline.
    log_p = torch.log_softmax(out["yards"], -1)
    tail = torch.logcumsumexp(log_p.flip(-1), -1).flip(-1)
    target = b["yards"].unsqueeze(-1)
    yards_nll = -torch.where(b["censored"].unsqueeze(-1) > 0, tail.gather(-1, target), log_p.gather(-1, target)).squeeze(-1)
    yards_weight = b["has_yards"] * mask
    yards_part = ((yards_nll * yards_weight).sum() / yards_weight.sum().clamp(min=1), yards_weight.sum())
    isin = lambda kinds: torch.isin(kind, torch.tensor(kinds)).float()
    parts = {"type": masked("type", kind, torch.ones_like(mask)), "who": masked("who", b["who"], isin(WHO_TYPES)),
             "qb": masked("qb", b["qb"], isin(QB_TYPES)), "res": masked("res", b["res"], isin(RESULT_TYPES)),
             "yards": yards_part, "clock": masked("clock", b["clock"], torch.ones_like(mask))}
    # Sum of per-event log losses: every head weighted by how often it is used.
    total = sum(value * count for value, count in parts.values()) / mask.sum()
    report = {name: float(value.detach()) for name, (value, _) in parts.items()}
    if kl is not None:
        # The ELBO per event: reconstruction plus the KL of both teams' latents, spread over the game's events.
        report["kl_per_team_game"] = float(kl.detach()) / (2 * len(mask))
        report["elbo"] = float((total + kl / mask.sum()).detach())
        total = total + beta * kl / mask.sum()
    return total, report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--latent", type=int, default=0, help="size of the per-team-game latent effect (0 = none)")
    parser.add_argument("--anneal", type=int, default=5, help="epochs over which the KL weight rises to 1")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    events, context = pd.read_parquet(args.data / "events.parquet"), pd.read_parquet(args.data / "context.parquet")
    events = events[events.season.isin([*TRAIN_SEASONS, *VALID_SEASONS])]
    games = game_tensors(events, context)
    train = [g for g in games if g["season"] in TRAIN_SEASONS]
    valid = [g for g in games if g["season"] in VALID_SEASONS]
    ctx_dim = train[0]["ctx"].shape[1]
    net = Net(ctx_dim, args.hidden, latent=args.latent)
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(train) / args.batch))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-3, total_steps=steps, pct_start=0.1)
    valid_batches = [batch(valid[i:i + 64]) for i in range(0, len(valid), 64)]
    best, history = np.inf, []
    print(f"{len(train)} train games, {len(valid)} valid games, {sum(p.numel() for p in net.parameters()):,} parameters", flush=True)
    for epoch in range(args.epochs):
        started = time.time()
        net.train()
        order = rng.permutation(len(train))
        for i in range(0, len(order), args.batch):
            beta = min(1.0, (epoch + i / len(order)) / args.anneal) if args.latent else 1.0
            loss, _ = losses(net, batch([train[j] for j in order[i:i + args.batch]]), beta)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        net.eval()
        with torch.no_grad():
            results = [losses(net, b) for b in valid_batches]
        total = float(np.mean([float(r[0]) for r in results]))
        parts = {k: round(float(np.mean([r[1][k] for r in results])), 4) for k in results[0][1]}
        history.append({"epoch": epoch, "valid": total, **parts, "seconds": round(time.time() - started)})
        print(history[-1], flush=True)
        # With a latent, only epochs at full KL weight are candidates (the validation loss is the full ELBO).
        if total < best and (not args.latent or epoch >= args.anneal):
            best = total
            torch.save(net.state_dict(), args.output / "net.pt")
    (args.output / "meta.json").write_text(json.dumps({"ctx_dim": ctx_dim, "hidden": args.hidden, "latent": args.latent, "history": history}, indent=1))


if __name__ == "__main__":
    main()
