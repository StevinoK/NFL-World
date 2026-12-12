"""Mixed-strategy equilibrium of the run/pass game implied by the measured sensitivities.

Model, per situation bucket. The defense picks how pass-ready to be, d in [0, 1]; its read p (pass probability at
the snap) stands in for d. Expected EPA is linear in d:
    pass:  A_P(d) = L_P - b_P (d - pbar_P)        run:  A_R(d) = L_R + b_R (d - pbar_R)
L_P, L_R are the game-state EPA expectations for each call at the bucket's plays (cross-fitted, counterfactual
for the call not made), pbar the mean read when that call was made, and b_P, b_R the slopes of adjusted EPA on
p (situation and team strength removed), with p_sit held fixed so only tendency/look variation identifies them.
Zero-sum: the defense picks d to minimise q A_P(d) + (1-q) A_R(d); the offense picks q to maximise it.
    interior equilibrium: q* = b_R / (b_P + b_R),  d* = (L_P - L_R + b_P pbar_P + b_R pbar_R) / (b_P + b_R)
If d* > 1, passing beats running even against a fully pass-ready defense: the equilibrium is pure pass (q* = 1).
Reads scored.parquet and the adjusted EPA built in efficiency.py; writes equilibrium.csv.
"""
import os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

OUT_DIR = os.environ.get("OUT_DIR", "outputs/predictability")
SIT = ["down", "ydstogo", "yardline_100", "goal_to_go", "qtr", "half_seconds_remaining", "game_seconds_remaining",
       "score_differential", "wp", "posteam_timeouts_remaining", "defteam_timeouts_remaining", "home", "off_spread",
       "total_line"]

df = pd.read_parquet(os.path.join(OUT_DIR, "scored.parquet"))
df = df[(df.qtr <= 4)].reset_index(drop=True)
df["total_line"] = df.total_line.astype(float)
df["call"] = np.where(df.is_pass == 1, "pass", "run")

# Counterfactual game-state EPA for each call, leave-one-season-out.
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


def two_way_demean(d, col, iters=6):
    x = d[col] - d[col].mean()
    for _ in range(iters):
        x = x - x.groupby([d.season, d.posteam, d.call]).transform("mean")
        x = x - x.groupby([d.season, d.defteam, d.call]).transform("mean")
    return x


df["adj_epa"] = two_way_demean(df.assign(r=df.epa - np.where(df.is_pass == 1, df.cf_pass, df.cf_run)), "r")


def slope(g):
    """Adjusted EPA on p_snap holding p_sit fixed; returns slope per unit of p and its game-clustered SE."""
    X = np.column_stack([np.ones(len(g)), g.p_snap, g.p_sit]); y = g.adj_epa.values
    XtX = np.linalg.inv(X.T @ X); b = XtX @ X.T @ y; e = y - X @ b
    S = pd.DataFrame(X * e[:, None]).groupby(g.game_id.values).sum().values
    return b[1], np.sqrt((XtX @ S.T @ S @ XtX)[1, 1])


d0 = df[(df.season <= 2025) & (df.neutral == 1)]
BUCKETS = {
    "1st & 10": (d0.down == 1) & (d0.ydstogo == 10),
    "2nd & 7+": (d0.down == 2) & (d0.ydstogo >= 7),
    "2nd & 3-6": (d0.down == 2) & d0.ydstogo.between(3, 6),
    "2nd & 1-2": (d0.down == 2) & (d0.ydstogo <= 2),
    "3rd & 1-2": (d0.down == 3) & (d0.ydstogo <= 2),
    "3rd & 3-6": (d0.down == 3) & d0.ydstogo.between(3, 6),
    "1st & 2nd down, all": d0.down <= 2,
}
rows = []
for name, mask in BUCKETS.items():
    g = d0[mask]
    P, R = g[g.is_pass == 1], g[g.is_pass == 0]
    bP, seP = slope(P); bR, seR = slope(R)
    bP, bR = -bP, bR  # sensitivities: how much each call loses/gains as the defense leans pass
    LP, LR = g.cf_pass.mean(), g.cf_run.mean()
    pP, pR = P.p_snap.mean(), R.p_snap.mean()
    q = bR / (bP + bR)
    q_se = np.sqrt((bP * seR) ** 2 + (bR * seP) ** 2) / (bP + bR) ** 2
    dstar = (LP - LR + bP * pP + bR * pR) / (bP + bR)
    gap_at_full = (LP - bP * (1 - pP)) - (LR + bR * (1 - pR))  # pass minus run EPA if the defense is fully pass-ready
    rows.append({"bucket": name, "plays": len(g), "actual_pass_rate": g.is_pass.mean(),
                 "b_pass": bP, "b_pass_se": seP, "b_run": bR, "b_run_se": seR,
                 "pass_epa_expected": LP, "run_epa_expected": LR, "read_on_passes": pP, "read_on_runs": pR,
                 "q_interior": q, "q_interior_se": q_se, "d_star": dstar, "pass_minus_run_vs_full_pass_d": gap_at_full,
                 "q_equilibrium": q if 0 <= dstar <= 1 else (1.0 if dstar > 1 else 0.0),
                 # factor k on both slopes that would put d* at exactly 1 (scaling slopes moves only the gap term)
                 "slope_multiple_needed": (LP - LR) / ((bP + bR) * (1 - (bP * pP + bR * pR) / (bP + bR)))})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT_DIR, "equilibrium.csv"), index=False)
pd.set_option("display.width", 250)
print(out.round(3).to_string())
