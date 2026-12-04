"""Score prototype runs with nflsim.sim.joint_outcomes, unchanged, reading play-by-play from the parquet folder.

joint_outcomes imports nfl_data_py (through bayesian_history) only to load play-by-play; that package does not
install on newer Pythons, so an empty stand-in module is registered when it is missing. Each run folder is scored
on its own season's plays, then the per-team-game scores and pairs are pooled for the summary, so runs for
several seasons can be combined.

--perfect N also scores each run against its own draws N times (one simulation per game stands in for the outcome,
the rest are the forecast). A correct model would show exactly those gaps, so `real_gap` (perfect-model observed
correlation minus the real observed correlation, same estimator on both sides) separates model error from what
the metric itself produces for discrete, tie-heavy stats.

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


SEASON = None  # --season, for run folders without constants.json (play-engine runs)


def run_season(run):
    path = Path(run) / "constants.json"
    season = json.loads(path.read_text()).get("season") if path.exists() else None
    if season is None and SEASON is None:
        raise SystemExit(f"{run} has no constants.json with a season; pass --season")
    return int(season if season is not None else SEASON)


def evaluate(runs, data_dir, perfect=0):
    scores, pairs, self_scores, self_pairs = [], [], [], []
    for run in runs:
        pbp = pd.read_parquet(Path(data_dir) / f"pbp_{run_season(run)}.parquet")
        sims, slots = jo.simulated(Path(run))
        actual = jo.observed(Path(run), slots, pbp)
        run_scores = jo.score(sims, actual)
        scores.append(run_scores)
        pairs.append(jo.pair_scores(sims, run_scores, jo.PAIRS))
        for rep in range(perfect):
            pseudo = sims[sims.simulation == rep].drop(columns="simulation")
            forecast = sims[sims.simulation != rep]
            rep_scores = jo.score(forecast, pseudo, seed=rep + 1)
            self_scores.append(rep_scores.assign(rep=rep))
            self_pairs.append(jo.pair_scores(forecast, rep_scores, jo.PAIRS).assign(rep=rep))
    scores, pairs = pd.concat(scores, ignore_index=True), pd.concat(pairs, ignore_index=True)
    margin, depend = jo.marginal(scores), jo.dependence(pairs)
    if perfect:
        self_pairs = pd.concat(self_pairs, ignore_index=True)
        baseline = self_pairs.groupby(["pair", "rep"], sort=False).apply(lambda f: f.z_a.corr(f.z_b)).groupby("pair").mean()
        depend["perfect_model_observed"] = depend.pair.map(baseline)
        depend["real_gap"] = depend.perfect_model_observed - depend.observed_corr
        self_margin = jo.marginal(pd.concat(self_scores, ignore_index=True))
        margin["perfect_model_dispersion"] = margin.outcome.map(self_margin.set_index("outcome").dispersion)
    return scores, margin, pairs, depend


def summary(label, scores, margin, depend):
    extra = {"mean_abs_real_gap": float(depend.real_gap.abs().mean())} if "real_gap" in depend else {}
    return {"label": label, "games": int(scores.game_id.nunique()),
            "mean_crps_points": float(margin.set_index("outcome").crps.get("team.points")),
            "mean_abs_log_dispersion": float(np.abs(np.log(margin.dispersion)).mean()),
            "mean_abs_corr_gap": float(depend.corr_gap.abs().mean()),
            "mean_dependence_gain": float(depend.dependence_gain.mean()), **extra}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="label=run_dir[,run_dir...]")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=jo.BOOTSTRAP)
    parser.add_argument("--perfect", type=int, default=0, help="perfect-model replicates per run (0 = skip)")
    parser.add_argument("--season", type=int, help="season for run folders without constants.json")
    args = parser.parse_args()
    global SEASON
    SEASON = args.season
    jo.BOOTSTRAP = args.bootstrap
    args.output.mkdir(parents=True, exist_ok=True)
    margins, dependences, rows = [], [], []
    for spec in args.run:
        label, paths = spec.split("=", 1)
        scores, margin, pairs, depend = evaluate([Path(p) for p in paths.split(",")], args.data, args.perfect)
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
        columns = ["label", "pair", "sim_rank_corr", "observed_corr", "observed_corr_se", "corr_gap", "dependence_gain"]
        columns += ["real_gap"] if "real_gap" in dependences else []
        print(dependences[columns].to_string(index=False))
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
