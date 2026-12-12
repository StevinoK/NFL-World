"""Run/pass equilibrium without the straight-line assumption, two ways.

A. Curved payoffs in the defense's read. Expected EPA for each call as a curve in d (the read at the snap):
   linear, quadratic, natural cubic spline (straight beyond the outer knots), and linear in logit(d) with
   certainty capped at 99%. Each curve is fitted to adjusted EPA (situation and both teams' strength removed)
   with the game-state read p_sit held fixed, then anchored to the game-state EPA level of each call. The
   zero-sum game max_q min_d [q A_P(d) + (1-q) A_R(d)] is solved on a grid of d in [0, 1].
B. The defense's action instead of its read. Box count (5 or fewer, 6, 7, 8+) is a choice defenses actually
   make at every extreme, so no extrapolation: a 2 x 4 matrix game per situation, with each cell the
   game-state EPA level of the call plus its mean adjusted EPA against that box. Also within 11 personnel
   only, since box count partly follows the offense's personnel.
Uncertainty: Poisson bootstrap over games (each game's plays get one weight), 200 replicates.
Reads scored.parquet; writes equilibrium_curves.csv and equilibrium_box.csv to OUT_DIR.
"""
import os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

OUT_DIR = os.environ.get("OUT_DIR", "outputs/predictability")
B = 200
SIT = ["down", "ydstogo", "yardline_100", "goal_to_go", "qtr", "half_seconds_remaining", "game_seconds_remaining",
       "score_differential", "wp", "posteam_timeouts_remaining", "defteam_timeouts_remaining", "home", "off_spread",
       "total_line"]
rng = np.random.default_rng(0)

df = pd.read_parquet(os.path.join(OUT_DIR, "scored.parquet"))
df = df[(df.qtr <= 4) & (df.season <= 2025)].reset_index(drop=True)
df["total_line"] = df.total_line.astype(float)
df["call"] = np.where(df.is_pass == 1, "pass", "run")

cf = {1: np.full(len(df), np.nan), 0: np.full(len(df), np.nan)}
for s in sorted(df.season.unique()):
    tr, te = df.season != s, df.season == s
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=32, min_samples_leaf=400,
                                      l2_regularization=1.0, random_state=0)
    m.fit(df.loc[tr, SIT + ["is_pass"]], df.loc[tr, "epa"])
    for c in (0, 1):
        X = df.loc[te, SIT + ["is_pass"]].copy(); X["is_pass"] = c
        cf[c][te.values] = m.predict(X)
df["cf_pass"], df["cf_run"] = cf[1], cf[0]
df["resid"] = df.epa - np.where(df.is_pass == 1, df.cf_pass, df.cf_run)
x = df.resid - df.resid.mean()
for _ in range(6):
    x = x - x.groupby([df.season, df.posteam, df.call]).transform("mean")
    x = x - x.groupby([df.season, df.defteam, df.call]).transform("mean")
df["adj"] = x

d0 = df[df.neutral == 1]
BUCKETS = {
    "1st & 2nd down, all": d0.down <= 2,
    "1st & 10": (d0.down == 1) & (d0.ydstogo == 10),
    "2nd & 7+": (d0.down == 2) & (d0.ydstogo >= 7),
    "2nd & 1-2": (d0.down == 2) & (d0.ydstogo <= 2),
    "3rd & 1-2": (d0.down == 3) & (d0.ydstogo <= 2),
}
GRID = np.linspace(0, 1, 201)
QGRID = np.linspace(0, 1, 1001)


def solve(AP, AR):
    """Offense's equilibrium pass rate and the game value, for payoff columns AP, AR (one per defensive option)."""
    v = np.min(QGRID[:, None] * AP[None, :] + (1 - QGRID[:, None]) * AR[None, :], axis=1)
    i = int(np.argmax(v))
    return QGRID[i], v[i]


# ---------- A. curved payoffs in the read ----------
def basis(p, form, knots=None):
    if form == "linear":
        return p[:, None]
    if form == "quadratic":
        return np.column_stack([p, p ** 2])
    if form == "logit":
        q = np.clip(p, 0.01, 0.99)
        return np.log(q / (1 - q))[:, None]
    if form == "spline":  # natural cubic spline, linear beyond the outer knots
        k = knots
        d = lambda j: (np.clip(p - k[j], 0, None) ** 3 - np.clip(p - k[-1], 0, None) ** 3) / (k[-1] - k[j])
        return np.column_stack([p] + [d(j) - d(len(k) - 2) for j in range(len(k) - 2)])


def fit_curve(g, form, w, knots):
    X = np.column_stack([np.ones(len(g)), basis(g.p_snap.values, form, knots), g.p_sit.values])
    Xw = X * w[:, None]
    beta = np.linalg.lstsq(Xw.T @ X, Xw.T @ g.adj.values, rcond=None)[0]
    f = lambda p: basis(p, form, knots) @ beta[1:-1]
    return f


rows_a = []
for name, mask in BUCKETS.items():
    g = d0[mask]
    games = g.game_id.astype("category").cat.codes.values
    ng = games.max() + 1
    share_hi = (g.p_snap >= 0.9).mean(); share_lo = (g.p_snap < 0.1).mean()
    for form in ("linear", "quadratic", "spline", "logit"):
        res = []
        for b in range(B + 1):
            w = np.ones(len(g)) if b == 0 else rng.poisson(1.0, ng)[games].astype(float)
            P, R = g.is_pass.values == 1, g.is_pass.values == 0
            curves = {}
            for c, sel in (("pass", P), ("run", R)):
                gc = g[sel]
                knots = np.quantile(gc.p_snap, [0.05, 0.35, 0.65, 0.95])
                f = fit_curve(gc, form, w[sel], knots)
                lvl = np.average(gc["cf_" + c], weights=w[sel])
                pbar = np.average(gc.p_snap, weights=w[sel])
                curves[c] = lvl + f(GRID) - np.average(f(gc.p_snap.values), weights=w[sel])  # anchored at the mean read
            q, v = solve(curves["pass"], curves["run"])
            res.append((q, v, curves["pass"][-1] - curves["run"][-1], curves["pass"][0] - curves["run"][0]))
        res = np.array(res)
        rows_a.append({"bucket": name, "form": form, "plays": len(g), "actual_pass_rate": g.is_pass.mean(),
                       "share_read_90plus": share_hi, "share_read_under10": share_lo,
                       "q_star": res[0, 0], "q_lo": np.quantile(res[1:, 0], 0.05), "q_hi": np.quantile(res[1:, 0], 0.95),
                       "share_pure_pass": (res[1:, 0] >= 0.999).mean(),
                       "pass_minus_run_at_d1": res[0, 2], "pass_minus_run_at_d0": res[0, 3], "value": res[0, 1]})
    print(name, "done")
curves_out = pd.DataFrame(rows_a)
curves_out.to_csv(os.path.join(OUT_DIR, "equilibrium_curves.csv"), index=False)
pd.set_option("display.width", 250)
print(curves_out.round(3).to_string())

# ---------- B. box count as the defense's action ----------
BOX = [(-1, 5, "5 or fewer"), (6, 6, "6"), (7, 7, "7"), (8, 20, "8+")]
d1 = d0[d0.defenders_in_box.notna()].copy()
d1["box"] = pd.cut(d1.defenders_in_box, [-1, 5, 6, 7, 20], labels=[b[2] for b in BOX])
d1["is11"] = (d1.n_rb == 1) & (d1.n_te == 1) & (d1.n_wr == 3)
rows_b = []
for scope, base in (("all personnel", d1), ("11 personnel", d1[d1.is11])):
    for name, mask in BUCKETS.items():
        g = base[mask.reindex(base.index, fill_value=False)]
        games = g.game_id.astype("category").cat.codes.values
        ng = games.max() + 1
        # per game x call x box sums, so a replicate is a weighted sum
        g = g.assign(gi=games)
        agg = g.groupby(["gi", "call", "box"], observed=False).agg(s=("adj", "sum"), n=("adj", "size"),
                                                                  lp=("cf_pass", "sum"), lr=("cf_run", "sum")).reset_index()
        res, cells = [], None
        for b in range(B + 1):
            w = np.ones(ng) if b == 0 else rng.poisson(1.0, ng).astype(float)
            a = agg.assign(w=w[agg.gi.values])
            tot = a.assign(ws=a.s * a.w, wn=a.n * a.w).groupby(["call", "box"], observed=False)[["ws", "wn"]].sum()
            mean = tot.ws / tot.wn
            n_all = (a.n * a.w).sum()
            LP, LR = (a.lp * a.w).sum() / n_all, (a.lr * a.w).sum() / n_all
            AP = LP + mean.loc["pass"].values; AR = LR + mean.loc["run"].values
            if b == 0:
                cells = (AP, AR, tot.wn.loc["pass"].values, tot.wn.loc["run"].values)
            res.append(solve(AP, AR)[0])
        res = np.array(res)
        AP, AR, nP, nR = cells
        r = {"scope": scope, "bucket": name, "plays": len(g), "actual_pass_rate": g.is_pass.mean(),
             "q_star": res[0], "q_lo": np.quantile(res[1:], 0.05), "q_hi": np.quantile(res[1:], 0.95),
             "share_pure_pass": (res[1:] >= 0.999).mean()}
        for i, (_, _, lab) in enumerate(BOX):
            r[f"pass_{lab}"], r[f"run_{lab}"] = AP[i], AR[i]
            r[f"n_pass_{lab}"], r[f"n_run_{lab}"] = int(nP[i]), int(nR[i])
        rows_b.append(r)
box_out = pd.DataFrame(rows_b)
box_out.to_csv(os.path.join(OUT_DIR, "equilibrium_box.csv"), index=False)
print(box_out.round(3).to_string())
