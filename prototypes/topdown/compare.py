"""Paired comparison of two scored runs on the same team-games.

Reads the <label>_scores.csv files score.py writes (one row per team-game and outcome, with CRPS and PIT), keeps
the team-games both runs scored, and reports per outcome the mean CRPS difference (b - a; negative means b is
better) with a 95% interval clustered by game. It also gives each run's dispersion on the common rows and the
pooled CRPS change in percent.

    python compare.py --a <score dir>/A_scores.csv --b <score dir>/B_scores.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def clustered(frame, column):
    """Mean of `column` and its standard error with games as clusters."""
    by_game = frame.groupby("game_id")[column].agg(["sum", "size"])
    n = len(by_game)
    mean = by_game["sum"].sum() / by_game["size"].sum()
    residual = by_game["sum"] - mean * by_game["size"]
    se = np.sqrt(n / max(n - 1, 1) * (residual ** 2).sum()) / by_game["size"].sum()
    return mean, se


def compare(a, b):
    keys = ["game_id", "team", "outcome"]
    a = a[~a.outcome.str.startswith("opp.")]
    b = b[~b.outcome.str.startswith("opp.")]
    both = a[[*keys, "crps", "pit"]].merge(b[[*keys, "crps", "pit"]], on=keys, suffixes=("_a", "_b"))
    both["diff"] = both.crps_b - both.crps_a
    both["rel"] = both["diff"] / both.groupby("outcome").crps_a.transform("mean")
    rows = []
    for outcome, part in both.groupby("outcome"):
        mean, se = clustered(part, "diff")
        rows.append({"outcome": outcome, "team_games": len(part), "crps_a": part.crps_a.mean(), "crps_b": part.crps_b.mean(),
                     "diff": mean, "ci95": 1.96 * se, "dispersion_a": 12 * part.pit_a.var(), "dispersion_b": 12 * part.pit_b.var()})
    table = pd.DataFrame(rows)
    rel_mean, rel_se = clustered(both, "rel")
    return table, {"games": int(both.game_id.nunique()), "crps_change_pct": 100 * rel_mean, "ci95_pct": 196 * rel_se}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    table, overall = compare(pd.read_csv(args.a), pd.read_csv(args.b))
    if args.output:
        table.to_csv(args.output, index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))
    print(f"{overall['games']} games; mean CRPS change b vs a: {overall['crps_change_pct']:+.2f}% ± {overall['ci95_pct']:.2f}% (95%, by game)")


if __name__ == "__main__":
    main()
