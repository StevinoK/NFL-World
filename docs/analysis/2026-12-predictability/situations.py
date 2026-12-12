"""Play-caller tendencies in named situations, and how readable each caller's calls are.

Reads scored.parquet from OUT_DIR; writes callers.csv and situations.csv. Rates are shrunk toward the league rate
for that situation and season mix (beta prior worth PRIOR plays) so small samples rank sensibly; raw rates and
counts are kept beside them.
"""
import os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

OUT_DIR = os.environ.get("OUT_DIR", "outputs/predictability")
PRIOR = 25

df = pd.read_parquet(os.path.join(OUT_DIR, "scored.parquet"))
base = df.neutral == 1
clean_prev = (df.prev_penalty == 0)
SITUATIONS = {  # name -> (mask, column whose mean is reported, what the rate means)
    "1st & 10": (base & (df.down == 1) & (df.ydstogo == 10) & (df.yardline_100 > 10), "is_pass", "pass rate"),
    "2nd & 10 after incompletion": (base & (df.down == 2) & (df.ydstogo == 10) & (df.prev_down == 1)
                                    & (df.prev_ydstogo == 10) & (df.prev_incomplete == 1) & clean_prev, "run", "run rate"),
    "2nd & 10 after no-gain run": (base & (df.down == 2) & (df.ydstogo == 10) & (df.prev_down == 1)
                                   & (df.prev_ydstogo == 10) & (df.prev_pass == 0) & (df.prev_yards == 0) & clean_prev,
                                   "run", "run rate"),
    "2nd & 1-2": (base & (df.down == 2) & (df.ydstogo <= 2) & (df.yardline_100 > 5), "is_pass", "pass rate"),
    "3rd & 1": (base & (df.down == 3) & (df.ydstogo == 1) & (df.yardline_100 > 1), "run", "run rate"),
    "3rd & 2": (base & (df.down == 3) & (df.ydstogo == 2), "run", "run rate"),
    "4th & 1 (going for it)": (base & (df.down == 4) & (df.ydstogo == 1) & (df.yardline_100 > 1), "run", "run rate"),
}
df["run"] = 1 - df.is_pass


def shrink(k, n, p0):
    return (k + PRIOR * p0) / (n + PRIOR)


rows = []
for name, (mask, col, label) in SITUATIONS.items():
    sub = df[mask]
    league = sub.groupby("season")[col].mean()
    by = sub.groupby(["off_play_caller", "season", "posteam"]).agg(k=(col, "sum"), n=(col, "size")).reset_index()
    by["situation"], by["label"], by["league"] = name, label, by.season.map(league)
    rows.append(by)
sit = pd.concat(rows, ignore_index=True)
sit.to_csv(os.path.join(OUT_DIR, "situations_by_caller_season.csv"), index=False)

# League rates by season for each situation.
lg = sit.groupby(["situation", "season"]).apply(lambda g: g.k.sum() / g.n.sum(), include_groups=False).unstack()
print(lg.round(3).to_string())

# Caller-level, pooled over all seasons they called (league expectation matched to their seasons).
car = sit.assign(exp=sit.league * sit.n).groupby(["situation", "off_play_caller"]).agg(
    k=("k", "sum"), n=("n", "sum"), exp=("exp", "sum"), seasons=("season", "nunique"),
    first=("season", "min"), last=("season", "max")).reset_index()
car["rate"] = car.k / car.n
car["league"] = car.exp / car.n
car["shrunk"] = shrink(car.k, car.n, car.league)
car["vs_league"] = car.shrunk - car.league
car.to_csv(os.path.join(OUT_DIR, "situations.csv"), index=False)

# Readability: on neutral 1st/2nd downs, how well do the models guess this caller's calls?
ed = df[base & (df.down <= 2)].copy()
ed["ll_game"] = -(ed.is_pass * np.log(ed.p_game) + (1 - ed.is_pass) * np.log(1 - ed.p_game))
ed["ll_snap"] = -(ed.is_pass * np.log(ed.p_snap) + (1 - ed.is_pass) * np.log(1 - ed.p_snap))
ed["hit_snap"] = ((ed.p_snap > .5) == ed.is_pass).astype(float)
ed["hit_game"] = ((ed.p_game > .5) == ed.is_pass).astype(float)
ed["resid"] = ed.is_pass - ed.p_sit
ed["charted"] = ed.n_rb.notna()


def caller_stats(g):
    c = g[g.charted]
    out = {
        "plays": len(g), "seasons": g.season.nunique(), "first": g.season.min(), "last": g.season.max(),
        "teams": "/".join(sorted(g.posteam.unique())),
        "pass_rate": g.is_pass.mean(), "proe": g.resid.mean(),
        "guess_pre_huddle": g.hit_game.mean(),
        "guess_at_snap": c.hit_snap.mean() if len(c) > 200 else np.nan,
        # The run/pass tell from what the offense shows before the snap: drop in log loss from p_game to p_snap.
        "tell": (c.ll_game - c.ll_snap).mean() if len(c) > 200 else np.nan,
        # Streakiness: pass-rate-over-expected after a pass minus after a run (same drive).
        "after_pass_minus_after_run": g.loc[g.prev_pass == 1, "resid"].mean() - g.loc[g.prev_pass == 0, "resid"].mean(),
        "epa_pass": g.loc[g.is_pass == 1, "epa"].mean(), "epa_run": g.loc[g.is_pass == 0, "epa"].mean(),
    }
    out["auc_at_snap"] = np.nan
    if len(c) > 200 and c.is_pass.nunique() == 2:
        out["auc_at_snap"] = roc_auc_score(c.is_pass, c.p_snap)
    return pd.Series(out)


callers = ed.groupby("off_play_caller").apply(caller_stats, include_groups=False).reset_index()
callers = callers[callers.plays >= 500].sort_values("guess_at_snap", ascending=False)
callers.to_csv(os.path.join(OUT_DIR, "callers.csv"), index=False)
print(callers.head(12).round(3).to_string())
print(callers.tail(12).round(3).to_string())
