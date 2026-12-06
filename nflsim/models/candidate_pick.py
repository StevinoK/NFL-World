"""Choose the targeted receiver or the ball carrier from every eligible player, not from fixed slots.

The slot models (target, rusher) give one logit per slot (QB1, WR1-4, RB1-3, TE1-3); training drops plays to anyone
else, and the simulator hands that share to the slotted players. Here one shared network scores each candidate:

    score_i = f(player_i features, player_i role, team usage totals, play context)

and the pick is a softmax over the team-game's candidates (every eligible QB/RB/WR/TE: active, not Out). Any roster
size works, and every player can be picked.

Rows: one per play with a label (the candidate's index) and a padded candidate block. Usage:

    python -m nflsim.models.candidate_pick rows --model target --seasons 2017 2025 --output <dir>
    python -m nflsim.models.candidate_pick fit --rows <dir> --model target --output <dir>
    python -m nflsim.models.candidate_pick sigma --rows <dir> --model target --fit <dir>

`sigma` fits a per-player-game random effect on the scores (a player's share moves with the game plan) on held-out
seasons and stores its sd as `game_effect_sd`; the simulator draws one effect per player per game.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nflsim.features.slots import RANK_STAT, SLOT_LIMITS, USAGE_COLUMNS, eligible

RECEIVER = ["deep", "medium", "short", "fd_bayes", "rz_bayes", "yac_bayes", "adot", "ypt"]
RUSHER = ["close_bayes", "explosive_bayes", "ypc_bayes", "rush_rate", "scramble_rate"]
POSITIONS = ["QB", "RB", "WR", "TE"]
CONTEXT = {
    "target": ["air_yards", "down", "ydstogo", "yardline_100", "score_differential", "game_seconds_remaining"],
    "rusher": ["down", "ydstogo", "yardline_100", "score_differential", "game_seconds_remaining"],
}
MAX_CANDIDATES = 24


def player_columns(model: str) -> list[str]:
    return RECEIVER if model == "target" else RUSHER


def fill_values(stats: pd.DataFrame, columns) -> dict:
    """What a missing feature becomes: no usage for usage shares, the median player otherwise."""
    return {column: 0.0 if column in USAGE_COLUMNS else float(stats[column].median()) for column in columns}


def candidates(roster: pd.DataFrame, players: pd.DataFrame, model: str) -> pd.DataFrame:
    """Every eligible player of each team-game with features, role and team usage shares."""
    rows = eligible(roster)
    if model == "target":
        rows = rows[rows.position.ne("QB")]  # quarterbacks are almost never targeted (0.01 a game)
    columns = player_columns(model)
    loaded = list(dict.fromkeys([*columns, *RANK_STAT.values()]))
    stats = players[["game_id", "player_id", *loaded]].drop_duplicates(["game_id", "player_id"])
    rows = rows[["game_id", "team", "player_id", "position", "depth_team"]].drop_duplicates(["game_id", "team", "player_id"])
    rows = rows.merge(stats, on=["game_id", "player_id"], how="left")
    fills = fill_values(stats, loaded)
    for column in loaded:
        missing = rows[column].isna()
        rows[f"{column}_missing"] = missing.astype(np.float32)
        rows[column] = rows[column].fillna(fills[column])
    keys = ["game_id", "team"]
    # Rank within position as rank_slots does: RBs by carry share, WRs/TEs by medium target share, QBs by depth chart.
    rows["_rank_value"] = np.select([rows.position.eq(p) for p in RANK_STAT], [rows[c] for c in RANK_STAT.values()],
                                    default=-pd.to_numeric(rows.depth_team, errors="coerce").fillna(9))
    rows["depth"] = pd.to_numeric(rows.depth_team, errors="coerce").fillna(5).clip(1, 5)
    rows = rows.sort_values([*keys, "position", "_rank_value", "depth"], ascending=[True, True, True, False, True])
    rows["rank"] = rows.groupby([*keys, "position"]).cumcount() + 1
    rows["beyond_slots"] = (rows["rank"] > rows.position.map(SLOT_LIMITS)).astype(np.float32)
    rows["rank"] = rows["rank"].clip(upper=6).astype(np.float32)
    for position in POSITIONS:
        rows[f"pos_{position}"] = rows.position.eq(position).astype(np.float32)
    for column in [c for c in columns if c in USAGE_COLUMNS]:
        total = rows.groupby(keys)[column].transform("sum")
        rows[f"{column}_share"] = np.where(total > 0, rows[column] / total.where(total > 0, 1.0), 0.0)
    rows["team_size"] = rows.groupby(keys).player_id.transform("size").astype(np.float32)
    return rows.drop(columns=["_rank_value", "depth_team"])


def feature_names(model: str) -> list[str]:
    columns = player_columns(model)
    return [*columns, *[f"{c}_missing" for c in columns], "depth", "rank", "beyond_slots",
            *[f"pos_{p}" for p in POSITIONS], *[f"{c}_share" for c in columns if c in USAGE_COLUMNS], "team_size"]


def plays(pbp: pd.DataFrame, model: str) -> pd.DataFrame:
    flag = lambda name: pd.to_numeric(pbp[name], errors="coerce").fillna(0).eq(1)
    if model == "target":
        frame = pbp[flag("pass_attempt") & ~flag("sack") & pbp.receiver_player_id.notna() & pbp.air_yards.notna()]
        frame = frame.rename(columns={"receiver_player_id": "chosen"})
    else:
        frame = pbp[flag("rush_attempt") & ~flag("qb_scramble") & ~flag("qb_kneel") & pbp.rusher_player_id.notna()]
        frame = frame.rename(columns={"rusher_player_id": "chosen"})
    keep = ["game_id", "posteam", "play_id", "chosen", *CONTEXT[model]]
    frame = frame[[c for c in keep if c in frame]].dropna(subset=["down"]).copy()
    frame["season"] = frame.game_id.str[:4].astype(int)
    return frame.reset_index(drop=True)


def build_arrays(play_rows: pd.DataFrame, cands: pd.DataFrame, model: str, exits: dict | None = None):
    """Padded arrays: X (plays, MAX, F) player features, C (plays, K) context, mask, label (-1: not a candidate)."""
    names = feature_names(model)
    cands = cands.sort_values(["game_id", "team", "rank", "player_id"])
    groups = {key: frame for key, frame in cands.groupby(["game_id", "team"], sort=False)}
    n = len(play_rows)
    X = np.zeros((n, MAX_CANDIDATES, len(names)), dtype=np.float32)
    mask = np.zeros((n, MAX_CANDIDATES), dtype=bool)
    label = np.full(n, -1, dtype=np.int64)
    ids = np.empty((n, MAX_CANDIDATES), dtype=object)
    blocks = {}
    for key, frame in groups.items():
        frame = frame.head(MAX_CANDIDATES)
        blocks[key] = (frame[names].to_numpy(np.float32), frame.player_id.to_numpy())
    snaps = play_rows.snap.to_numpy(float) if "snap" in play_rows else np.full(n, np.nan)
    for i, (game, team, chosen) in enumerate(zip(play_rows.game_id, play_rows.posteam, play_rows.chosen)):
        block = blocks.get((game, team))
        if block is None:
            continue
        values, players = block
        k = len(players)
        X[i, :k] = values
        mask[i, :k] = True
        gone = (exits or {}).get((game, team))
        if gone and np.isfinite(snaps[i]):
            # A player who has left the game is not a candidate for the rest of it (the simulator draws exits).
            mask[i, :k] &= ~np.array([gone.get(player, np.inf) < snaps[i] for player in players])
        ids[i, :k] = players
        hit = np.flatnonzero((players == chosen) & mask[i, :k])
        if hit.size:
            label[i] = hit[0]
    context = play_rows[CONTEXT[model]].astype(np.float32).to_numpy()
    context = np.nan_to_num(context)
    return X, context, mask, label, ids


def load_tables(seasons, inputs: Path, tables: Path):
    pbp = pd.read_parquet(inputs / "pbp.parquet")
    pbp = pbp[pbp.game_id.str[:4].astype(int).between(*seasons)]
    roster = pd.read_parquet(inputs / "roster.parquet")
    roster = roster[roster.game_id.isin(pbp.game_id.unique())]
    players = pd.read_csv(tables / "player_stats_wide.csv", dtype={"game_id": str, "player_id": str})
    players = players[players.game_id.isin(pbp.game_id.unique())]
    return pbp, roster, players


def stage_rows(args) -> None:
    from nflsim.features.training_data import canonicalize_teams
    pbp, roster, players = load_tables(tuple(args.seasons), args.inputs, args.tables)
    pbp, roster, players = [canonicalize_teams(table) for table in (pbp, roster, players)]
    from nflsim.features.exits import exit_snaps
    play_rows = plays(pbp, args.model)
    order, gone = exit_snaps(pbp, roster)
    play_rows = play_rows.merge(order[["game_id", "play_id", "snap"]], on=["game_id", "play_id"], how="left")
    exits = {key: dict(zip(frame.player_id, frame.exit_snap)) for key, frame in gone.groupby(["game_id", "posteam"])}
    cands = candidates(roster, players, args.model)
    X, context, mask, label, ids = build_arrays(play_rows, cands, args.model, exits)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / f"{args.model}_{args.seasons[0]}_{args.seasons[1]}"
    np.savez_compressed(f"{stem}.npz", X=X, context=context, mask=mask, label=label)
    stats = players[[c for c in dict.fromkeys([*player_columns(args.model), *RANK_STAT.values()]) if c in players]]
    Path(f"{stem}_fill.json").write_text(json.dumps(fill_values(stats, stats.columns)))
    play_rows.assign(n_candidates=mask.sum(1), label=label).to_parquet(f"{stem}_plays.parquet")
    pd.DataFrame(ids).to_parquet(f"{stem}_ids.parquet")
    found = label >= 0
    print(f"{args.model} {args.seasons}: {len(label)} plays, chosen player among candidates {found.mean():.3f}, "
          f"candidates per team-game mean {mask.sum(1).mean():.1f} max {mask.sum(1).max()}")
    beyond = X[np.arange(len(label))[found], label[found], feature_names(args.model).index("beyond_slots")]
    print(f"  picks of players beyond the slots: {beyond.mean():.3f}")


class CandidateScorer:
    """Shared per-candidate network: score = MLP([player features, play context]); softmax over the candidates."""

    def __init__(self, n_player: int, n_context: int, hidden: int = 64, seed: int = 0):
        import torch
        torch.manual_seed(seed)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_player + n_context, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, 1))

    def logits(self, X, context, mask):
        import torch
        n, k, _ = X.shape
        joined = torch.cat([X, context[:, None, :].expand(n, k, context.shape[1])], dim=2)
        scores = self.net(joined).squeeze(-1)
        return scores.masked_fill(~mask, float("-inf"))


def load_arrays(rows: Path, model: str, seasons: str):
    data = np.load(rows / f"{model}_{seasons}.npz")
    meta = pd.read_parquet(rows / f"{model}_{seasons}_plays.parquet")
    return data["X"], data["context"], data["mask"], data["label"], meta


def standardize(train_X, train_mask, train_context):
    flat = train_X[train_mask]
    x_mean, x_scale = flat.mean(0), flat.std(0) + 1e-6
    c_mean, c_scale = train_context.mean(0), train_context.std(0) + 1e-6
    return {"x_mean": x_mean.tolist(), "x_scale": x_scale.tolist(), "c_mean": c_mean.tolist(), "c_scale": c_scale.tolist()}


def tensors(X, context, mask, label, scaling):
    import torch
    X = (X - np.asarray(scaling["x_mean"], np.float32)) / np.asarray(scaling["x_scale"], np.float32)
    X = np.where(mask[:, :, None], X, 0.0).astype(np.float32)
    context = ((context - np.asarray(scaling["c_mean"], np.float32)) / np.asarray(scaling["c_scale"], np.float32)).astype(np.float32)
    return torch.as_tensor(X), torch.as_tensor(context), torch.as_tensor(mask), torch.as_tensor(label)


def nll(scorer, X, context, mask, label, batch: int = 8192) -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for start in range(0, len(label), batch):
            sl = slice(start, start + batch)
            logp = torch.log_softmax(scorer.logits(X[sl], context[sl], mask[sl]), dim=1)
            out.append(-logp.gather(1, label[sl].clamp(min=0)[:, None])[:, 0].numpy())
    return np.concatenate(out)


def slot_nll(scorer, X, context, mask, label, beyond_index: int, batch: int = 8192) -> np.ndarray:
    """Log loss renormalized over the slotted candidates only, for plays to a slotted player: comparable with the slot
    models' own log loss."""
    import torch
    out = []
    with torch.no_grad():
        for start in range(0, len(label), batch):
            sl = slice(start, start + batch)
            slotted = mask[sl] & (X[sl][:, :, beyond_index] <= 0)
            logits = scorer.logits(X[sl], context[sl], mask[sl]).masked_fill(~slotted, float("-inf"))
            logp = torch.log_softmax(logits, dim=1)
            out.append(-logp.gather(1, label[sl].clamp(min=0)[:, None])[:, 0].numpy())
    return np.concatenate(out)


def stage_fit(args) -> None:
    import torch
    torch.set_num_threads(args.threads)
    X, C, M, Y, meta = load_arrays(args.rows, args.model, "2017_2025")
    keep = Y >= 0
    seasons = meta.season.to_numpy()
    train = keep & (seasons <= args.train_through)
    valid = keep & (seasons == args.train_through + 1)
    scaling = standardize(X[train], M[train], C[train])
    names = feature_names(args.model)
    beyond_index = names.index("beyond_slots")
    tr = tensors(X[train], C[train], M[train], Y[train], scaling)
    va = tensors(X[valid], C[valid], M[valid], Y[valid], scaling)
    scorer = CandidateScorer(X.shape[2], C.shape[1], args.hidden, args.seed)
    optimizer = torch.optim.Adam(scorer.net.parameters(), lr=args.lr, weight_decay=1e-5)
    best, best_state, stale = np.inf, None, 0
    generator = torch.Generator().manual_seed(args.seed)
    for epoch in range(args.epochs):
        order = torch.randperm(len(tr[3]), generator=generator)
        scorer.net.train()
        for start in range(0, len(order), args.batch):
            idx = order[start:start + args.batch]
            logits = scorer.logits(tr[0][idx], tr[1][idx], tr[2][idx])
            loss = torch.nn.functional.cross_entropy(logits, tr[3][idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scorer.net.eval()
        valid_loss = float(nll(scorer, *va).mean())
        print(f"epoch {epoch}: valid log loss {valid_loss:.4f}", flush=True)
        if valid_loss < best - 1e-4:
            best, best_state, stale = valid_loss, {k: v.clone() for k, v in scorer.net.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    scorer.net.load_state_dict(best_state)
    report = {"model": args.model, "train_through": args.train_through, "valid_log_loss": best}
    tests = {"2025": (X, C, M, Y, meta, seasons == 2025)}
    if (args.rows / f"{args.model}_2026_2026.npz").is_file():
        X6, C6, M6, Y6, meta6 = load_arrays(args.rows, args.model, "2026_2026")
        tests["2026"] = (X6, C6, M6, Y6, meta6, np.ones(len(Y6), bool))
    for name, (x, c, m, y, _, rows) in tests.items():
        rows = rows & (y >= 0)
        t = tensors(x[rows], c[rows], m[rows], y[rows], scaling)
        slotted = x[rows][np.arange(rows.sum()), y[rows], beyond_index] <= 0
        report[name] = {"plays": int(rows.sum()), "log_loss_all": float(nll(scorer, *t).mean()),
                        "slotted_plays": int(slotted.sum()),
                        "log_loss_slotted_renormalized": float(slot_nll(scorer, *t, beyond_index)[slotted].mean())}
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(scorer.net.state_dict(), args.output / f"{args.model}_pick_model.pt")
    (args.output / f"{args.model}_pick.json").write_text(json.dumps(
        {"model": args.model, "features": names, "context": CONTEXT[args.model], "hidden": args.hidden,
         "fill": json.loads((args.rows / f"{args.model}_2017_2025_fill.json").read_text()),
         "max_candidates": MAX_CANDIDATES, "scaling": scaling, "report": report}, indent=1))
    print(json.dumps(report, indent=1))


SIGMA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5)


def game_effect_loglik(base: np.ndarray, mask: np.ndarray, label: np.ndarray, groups: np.ndarray, sigmas,
                       draws: int = 256, seed: int = 0) -> np.ndarray:
    """Marginal log likelihood of each sigma for a per-player-game random effect on the pick scores.

    Within a team-game every candidate k gets u_k ~ N(0, sigma^2), shared by all of that game's plays; the
    likelihood integrates u out by Monte Carlo (the same normal draws for every sigma, so differences are smooth)."""
    rng = np.random.default_rng(seed)
    totals = np.zeros(len(sigmas))
    order = np.argsort(groups, kind="stable")
    bounds = np.flatnonzero(np.r_[True, groups[order][1:] != groups[order][:-1], True])
    for start, stop in zip(bounds[:-1], bounds[1:]):
        rows = order[start:stop]
        b, m, y = base[rows], mask[rows], label[rows]
        z = rng.standard_normal((draws, b.shape[1]))
        for j, sigma in enumerate(sigmas):
            logits = np.where(m[None], b[None] + sigma * z[:, None, :], -np.inf)   # (draws, plays, K)
            top = logits.max(axis=2, keepdims=True)
            logp = logits - top - np.log(np.exp(logits - top).sum(axis=2, keepdims=True))
            per_draw = np.take_along_axis(logp, y[None, :, None], axis=2)[..., 0].sum(axis=1)
            peak = per_draw.max()
            totals[j] += peak + np.log(np.exp(per_draw - peak).mean())
    return totals


def stage_sigma(args) -> None:
    """Fit the game-effect sd on held-out seasons (default 2024-25, after train-through 2023) and check it on 2026;
    writes `game_effect_sd` into {model}_pick.json."""
    import torch
    spec_path = args.fit / f"{args.model}_pick.json"
    spec = json.loads(spec_path.read_text())
    scorer = CandidateScorer(len(spec["features"]), len(spec["context"]), spec["hidden"])
    scorer.net.load_state_dict(torch.load(args.fit / f"{args.model}_pick_model.pt", weights_only=True))
    scorer.net.eval()
    report = {}
    sets = {"fit": ("2017_2025", lambda meta: meta.season.between(*args.seasons))}
    if (args.rows / f"{args.model}_2026_2026.npz").is_file():
        sets["check_2026"] = ("2026_2026", lambda meta: meta.season.eq(2026))
    for name, (stem, choose) in sets.items():
        X, C, M, Y, meta = load_arrays(args.rows, args.model, stem)
        rows = choose(meta).to_numpy() & (Y >= 0)
        t = tensors(X[rows], C[rows], M[rows], Y[rows], spec["scaling"])
        with torch.no_grad():
            base = torch.cat([scorer.logits(t[0][i:i + 8192], t[1][i:i + 8192], t[2][i:i + 8192])
                              for i in range(0, len(t[3]), 8192)]).numpy()
        groups = (meta.game_id + "|" + meta.posteam).to_numpy()[rows]
        loglik = game_effect_loglik(np.where(np.isfinite(base), base, 0.0), M[rows], Y[rows], groups, SIGMA_GRID)
        gain = loglik - loglik[0]
        report[name] = {"plays": int(rows.sum()), "team_games": int(len(set(groups))),
                        "loglik_gain_vs_0": {str(s): round(float(g), 1) for s, g in zip(SIGMA_GRID, gain)}}
        print(name, report[name], flush=True)
    grid = np.array(SIGMA_GRID)
    gains = np.array([report["fit"]["loglik_gain_vs_0"][str(s)] for s in SIGMA_GRID])
    best = int(np.argmax(gains))
    sd = float(grid[best])
    if 0 < best < len(grid) - 1:
        # Parabola through the best grid point and its neighbours, for a value between grid points.
        a, b, _ = np.polyfit(grid[best - 1:best + 2], gains[best - 1:best + 2], 2)
        if a < 0:
            sd = float(np.clip(-b / (2 * a), grid[best - 1], grid[best + 1]))
    spec["game_effect_sd"] = round(sd, 3)
    spec.setdefault("report", {})["game_effect"] = report
    spec_path.write_text(json.dumps(spec, indent=1))
    print(f"{args.model}: game_effect_sd {sd:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    rows = sub.add_parser("rows")
    rows.add_argument("--model", choices=["target", "rusher"], required=True)
    rows.add_argument("--seasons", type=int, nargs=2, required=True)
    rows.add_argument("--inputs", type=Path, default=Path("nflsim/artifacts/inputs"))
    rows.add_argument("--tables", type=Path, required=True)
    rows.add_argument("--output", type=Path, required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--model", choices=["target", "rusher"], required=True)
    fit.add_argument("--rows", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--train-through", type=int, default=2023)
    fit.add_argument("--hidden", type=int, default=64)
    fit.add_argument("--lr", type=float, default=2e-3)
    fit.add_argument("--batch", type=int, default=512)
    fit.add_argument("--epochs", type=int, default=40)
    fit.add_argument("--patience", type=int, default=4)
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--threads", type=int, default=2)
    sigma = sub.add_parser("sigma", help="fit the per-player-game random effect sd on held-out seasons")
    sigma.add_argument("--model", choices=["target", "rusher"], required=True)
    sigma.add_argument("--rows", type=Path, required=True)
    sigma.add_argument("--fit", type=Path, required=True, help="folder with {model}_pick.json/.pt (updated in place)")
    sigma.add_argument("--seasons", type=int, nargs=2, default=(2024, 2025))
    args = parser.parse_args()
    {"rows": stage_rows, "fit": stage_fit, "sigma": stage_sigma}[args.stage](args)


if __name__ == "__main__":
    main()
