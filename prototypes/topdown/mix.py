"""Mix two simulators' runs into one (approach #7: a weighted mixture of generators).

For each game, the first round(w * S) simulations come from run A and the rest from run B, renumbered. B's player
rows are relabelled to A's slots by player id, so a player A calls WR2 and B calls WR3 is scored as one player.
B's players that A does not slot become untracked rows (RB8; they still count toward team rushing totals), and
A's slotted players that B leaves out get zero rows in B's simulations.

Pick w on past seasons (for example the lowest mean CRPS with no worse joint log score), then use it forward.

    python mix.py --a <run dir> --b <run dir> --weights 0.25,0.5,0.75 --output <parent dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

UNTRACKED = "RB8"


def align(b_players, a_slots):
    """Relabel B's offensive rows to A's slot names by player id."""
    tracked = b_players.position.str.match(r"^(QB|RB|WR|TE)\d$", na=False)
    relabel = b_players[tracked].merge(a_slots.rename(columns={"position": "a_position"}), on=["game_id", "team", "player_id"], how="left")
    relabel["position"] = relabel.a_position.fillna(UNTRACKED)
    return pd.concat([relabel.drop(columns="a_position"), b_players[~tracked]], ignore_index=True)


def fill_missing(b_players, a_slots, sims):
    """Zero rows for A's slotted players missing from B's simulations."""
    present = b_players[["game_id", "team", "player_id"]].drop_duplicates()
    missing = a_slots.merge(present, on=["game_id", "team", "player_id"], how="left", indicator=True)
    missing = missing[missing._merge.eq("left_only")].drop(columns="_merge")
    if missing.empty:
        return b_players
    rows = missing.merge(pd.DataFrame({"simulation": sims}), how="cross")
    stat_columns = [c for c in b_players.columns if c not in {"game_id", "team", "simulation", "position", "player_id", "player_name"}]
    for column in stat_columns:
        rows[column] = 0.0
    return pd.concat([b_players, rows], ignore_index=True)


def mix(a_dir, b_dir, weight, out_dir):
    raw = out_dir / "raw_games"
    raw.mkdir(parents=True, exist_ok=True)
    for a_path in sorted((a_dir / "raw_games").glob("*_players.csv")):
        b_path = b_dir / "raw_games" / a_path.name
        if not b_path.exists():
            continue
        a_players, b_players = pd.read_csv(a_path), pd.read_csv(b_path)
        a_scores = pd.read_csv(a_path.with_name(a_path.name.replace("_players", "")))
        b_scores = pd.read_csv(b_path.with_name(b_path.name.replace("_players", "")))
        common = sorted(set(a_scores.game_id) & set(b_scores.game_id))
        a_players, b_players = a_players[a_players.game_id.isin(common)], b_players[b_players.game_id.isin(common)]
        a_scores, b_scores = a_scores[a_scores.game_id.isin(common)], b_scores[b_scores.game_id.isin(common)]
        a_slots = (a_players[a_players.position.str.match(r"^(QB|RB|WR|TE)\d$", na=False)]
                   .groupby(["game_id", "team", "position"]).player_id.agg(lambda ids: ids.mode().iat[0]).reset_index())
        sims_a, sims_b = int(a_scores.simulation.max()) + 1, int(b_scores.simulation.max()) + 1
        take_a = int(round(weight * min(sims_a, sims_b)))
        take_b = min(sims_a, sims_b) - take_a
        b_players = fill_missing(align(b_players, a_slots), a_slots, sorted(b_scores.simulation.unique()))
        pick_a = lambda frame: frame[frame.simulation < take_a]
        pick_b = lambda frame: frame[frame.simulation < take_b].assign(simulation=lambda f: f.simulation + take_a)
        columns = sorted(set(a_players.columns) & set(b_players.columns), key=list(a_players.columns).index)
        players = pd.concat([pick_a(a_players)[columns], pick_b(b_players)[columns]], ignore_index=True)
        scores = pd.concat([pick_a(a_scores), pick_b(b_scores)[a_scores.columns]], ignore_index=True)
        players.to_csv(raw / a_path.name, index=False)
        scores.to_csv(raw / a_path.name.replace("_players", ""), index=False)
    pd.read_csv(a_dir / "backtest_2025_results.csv").to_csv(out_dir / "backtest_2025_results.csv", index=False)
    meta = json.loads((a_dir / "constants.json").read_text()) if (a_dir / "constants.json").exists() else {}
    (out_dir / "constants.json").write_text(json.dumps({"season": meta.get("season"), "a": str(a_dir), "b": str(b_dir), "weight_a": weight}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--weights", default="0.25,0.5,0.75")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for weight in (float(w) for w in args.weights.split(",")):
        mix(args.a, args.b, weight, args.output / f"mix_{weight:.2f}")


if __name__ == "__main__":
    main()
