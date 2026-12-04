"""Score prototype runs with nflsim.sim.joint_outcomes, unchanged, reading play-by-play from the parquet folder.

joint_outcomes imports nfl_data_py (through bayesian_history) only to load play-by-play; that package does not
install on newer Pythons, so an empty stand-in module is registered when it is missing. Each run folder is scored
on its own season's plays, then the per-team-game scores and pairs are pooled for the summary, so runs for
several seasons can be combined.

    python score.py --data <parquet dir> --run label=<run dir>[,<run dir>...] --output <dir>
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
try:
    importlib.import_module("nfl_data_py")
except ImportError:
    sys.modules["nfl_data_py"] = types.ModuleType("nfl_data_py")
jo = importlib.import_module("nflsim.sim.joint_outcomes")


def run_season(run):
    return int(json.loads((Path(run) / "constants.json").read_text())["season"])


def evaluate(runs, data_dir):
    scores, pairs = [], []
    for run in runs:
        pbp = pd.read_parquet(Path(data_dir) / f"pbp_{run_season(run)}.parquet")
        sims, slots = jo.simulated(Path(run))
        actual = jo.observed(Path(run), slots, pbp)
        run_scores = jo.score(sims, actual)
        scores.append(run_scores)
        pairs.append(jo.pair_scores(sims, run_scores, jo.PAIRS))
    scores, pairs = pd.concat(scores, ignore_index=True), pd.concat(pairs, ignore_index=True)
    return scores, jo.marginal(scores), pairs, jo.dependence(pairs)


def summary(label, scores, margin, depend):
    return {"label": label, "games": int(scores.game_id.nunique()),
            "mean_crps_points": float(margin.set_index("outcome").crps.get("team.points")),
            "mean_abs_log_dispersion": float(np.abs(np.log(margin.dispersion)).mean()),
            "mean_abs_corr_gap": float(depend.corr_gap.abs().mean()),
            "mean_dependence_gain": float(depend.dependence_gain.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="label=run_dir[,run_dir...]")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=jo.BOOTSTRAP)
    args = parser.parse_args()
    jo.BOOTSTRAP = args.bootstrap
    args.output.mkdir(parents=True, exist_ok=True)
    margins, dependences, rows = [], [], []
    for spec in args.run:
        label, paths = spec.split("=", 1)
        scores, margin, pairs, depend = evaluate([Path(p) for p in paths.split(",")], args.data)
        scores.to_csv(args.output / f"{label}_scores.csv", index=False)
        pairs.to_csv(args.output / f"{label}_pairs.csv", index=False)
        margins.append(margin.assign(label=label))
        dependences.append(depend.assign(label=label))
        rows.append(summary(label, scores, margin, depend))
    margins, dependences = pd.concat(margins), pd.concat(dependences)
    margins.to_csv(args.output / "marginal.csv", index=False)
    dependences.to_csv(args.output / "dependence.csv", index=False)
    pd.DataFrame(rows).to_csv(args.output / "summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200, "display.float_format", "{:.3f}".format):
        print(margins[["label", "outcome", "team_games", "dispersion", "dispersion_se", "bias", "crps", "coverage_80"]].to_string(index=False))
        print(dependences[["label", "pair", "sim_rank_corr", "observed_corr", "observed_corr_se", "corr_gap", "dependence_gain"]].to_string(index=False))
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
