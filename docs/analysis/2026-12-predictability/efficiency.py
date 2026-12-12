"""How passing and rushing results change with how sure the defense could be of the call.

Reads scored.parquet (OUT_DIR) and FTN charting (EXT_DIR/ftn_<season>.parquet, 2022+) for play-action.
"Adjusted" EPA and success are the residual from a game-state model that knows the call (so 3rd-and-1 runs are
not credited for being 3rd-and-1), then de-meaned within offense-season and defense-season for each play type
(so a good passing team is not credited for being good). Standard errors are clustered by game.
Writes curves.csv, decomposition.csv, box.csv and team_seasons.csv.
"""
import os
import numpy as np, pandas as pd

OUT_DIR = os.environ.get("OUT_DIR", "outputs/predictability")
EXT_DIR = os.environ.get("EXT_DIR", "data/ext")

df = pd.read_parquet(os.path.join(OUT_DIR, "scored.parquet"))
df = df[df.qtr <= 4].copy()
df["call"] = np.where(df.is_pass == 1, "pass", "run")

ftn = []
for y in range(2022, 2027):
    p = os.path.join(EXT_DIR, f"ftn_{y}.parquet")
    if os.path.exists(p):
        ftn.append(pd.read_parquet(p, columns=["nflverse_game_id", "nflverse_play_id", "is_play_action", "is_rpo",
                                                "is_screen_pass", "is_qb_sneak", "is_motion"]))
ftn = pd.concat(ftn).rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
ftn["play_id"] = ftn.play_id.astype(float)
df = df.merge(ftn.drop_duplicates(["game_id", "play_id"]), on=["game_id", "play_id"], how="left")


def two_way_demean(d, col, iters=6):
    x = d[col] - d[col].mean()
    for _ in range(iters):
        x = x - x.groupby([d.season, d.posteam, d.call]).transform("mean")
        x = x - x.groupby([d.season, d.defteam, d.call]).transform("mean")
    return x


df["r_epa"] = df.epa - df.exp_epa
df["r_succ"] = df.success - df.exp_succ
df["adj_epa"] = two_way_demean(df, "r_epa")
df["adj_succ"] = two_way_demean(df, "r_succ")


def clustered_mean(x, groups):
    x = np.asarray(x, float); m = x.mean(); n = len(x)
    s = pd.Series(x - m).groupby(np.asarray(groups)).sum().values
    return m, np.sqrt((s ** 2).sum()) / n


BINS = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001])


def curve(d, pcol, label):
    d = d.assign(bin=pd.cut(d[pcol], BINS, right=False, labels=False))
    rows = []
    for (call, b), g in d.groupby(["call", "bin"]):
        if len(g) < 300:
            continue
        r = {"measure": label, "call": call, "bin": int(b), "p_lo": BINS[b], "p_mid": g[pcol].mean(), "n": len(g),
             "share_of_call": np.nan}
        for c in ("epa", "success", "adj_epa", "adj_succ"):
            r[c], r[c + "_se"] = clustered_mean(g[c], g.game_id)
        rows.append(r)
    out = pd.DataFrame(rows)
    out["share_of_call"] = out.n / out.groupby("call").n.transform("sum")
    return out


curves = pd.concat([
    curve(df, "p_snap", "at snap"),
    curve(df, "p_game", "before the huddle"),
    curve(df, "p_sit", "game state only"),
    curve(df[df.neutral == 1], "p_snap", "at snap, neutral game state"),
    curve(df[(df.season >= 2022) & (df.is_play_action == 0) & (df.is_screen_pass == 0) & (df.is_rpo == 0)
             & (df.is_qb_sneak == 0)],
          "p_snap", "at snap, no play-action/screen/RPO/sneak (2022+)"),
    curve(df[df.season <= 2025], "p_snap", "at snap, 2016-2025 (personnel charted)"),
])
curves.to_csv(os.path.join(OUT_DIR, "curves.csv"), index=False)
show = curves[curves.measure == "at snap"]
print(show[["call", "p_lo", "n", "epa", "success", "adj_epa", "adj_epa_se", "adj_succ"]].round(3).to_string())


# Where does the surprise come from? Regress adjusted EPA on the two layers of expectation, by call.
def ols_clustered(y, X, groups):
    X = np.column_stack([np.ones(len(X)), X]); y = np.asarray(y)
    XtX_inv = np.linalg.inv(X.T @ X); b = XtX_inv @ X.T @ y; e = y - X @ b
    S = pd.DataFrame(X * e[:, None]).groupby(np.asarray(groups)).sum().values
    V = XtX_inv @ (S.T @ S) @ XtX_inv
    return b, np.sqrt(np.diag(V))


rows = []
d0 = df[df.season <= 2025]
for scope, d in [("all plays", d0), ("neutral", d0[d0.neutral == 1]), ("early downs", d0[d0.down <= 2]),
                 ("3rd/4th down", d0[d0.down >= 3]),
                 # Play-action, RPO and sneak flags exist from 2022 (FTN charting).
                 ("2022-25", d0[d0.season >= 2022]),
                 ("2022-25, passes with play-action", d0[(d0.season >= 2022) & (d0.is_play_action == 1) & (d0.call == "pass")]),
                 ("2022-25, no play-action/screen/RPO/sneak", d0[(d0.season >= 2022) & (d0.is_play_action == 0)
                                                                  & (d0.is_screen_pass == 0) & (d0.is_rpo == 0)
                                                                  & (d0.is_qb_sneak == 0)])]:
    for call, g in d.groupby("call"):
        # Expectation pieces, scaled per 10 points of pass probability.
        X = np.column_stack([(g.p_game - g.p_sit) * 10, (g.p_snap - g.p_game) * 10, g.p_sit * 10])
        for ycol in ("adj_epa", "adj_succ"):
            b, se = ols_clustered(g[ycol], X, g.game_id)
            rows.append({"scope": scope, "call": call, "outcome": ycol, "n": len(g),
                         "tendency_sequence": b[1], "tendency_sequence_se": se[1],
                         "presnap_look": b[2], "presnap_look_se": se[2], "game_state": b[3], "game_state_se": se[3]})
dec = pd.DataFrame(rows)
dec.to_csv(os.path.join(OUT_DIR, "decomposition.csv"), index=False)
print(dec.round(4).to_string())

# What the pre-snap look hides: play-action, screens, RPOs and sneaks by pass probability (2022-2025).
mix = (d0[d0.season >= 2022].assign(bin=lambda x: pd.cut(x.p_snap, BINS, right=False, labels=False))
       .groupby(["call", "bin"]).agg(n=("epa", "size"), play_action=("is_play_action", "mean"),
                                     screen=("is_screen_pass", "mean"), rpo=("is_rpo", "mean"),
                                     sneak=("is_qb_sneak", "mean"), shotgun=("shotgun", "mean"),
                                     under_center=("formation", lambda s: (s == "UNDER CENTER").mean())).reset_index())
mix["p_lo"] = BINS[mix.bin]
mix.to_csv(os.path.join(OUT_DIR, "mix.csv"), index=False)

# How well each level of knowledge guesses the call (all plays, then neutral 1st/2nd downs), 2016-2025.
from sklearn.metrics import log_loss, roc_auc_score
fit = []
for scope, d in [("all plays", d0), ("neutral 1st/2nd down", d0[(d0.neutral == 1) & (d0.down <= 2)])]:
    for col, label in [("p_sit", "game state only"), ("p_game", "before the huddle"), ("p_snap", "at snap")]:
        fit.append({"scope": scope, "model": label, "plays": len(d), "accuracy": ((d[col] > .5) == d.is_pass).mean(),
                    "auc": roc_auc_score(d.is_pass, d[col]), "log_loss": log_loss(d.is_pass, d[col])})
fit = pd.DataFrame(fit)
fit.to_csv(os.path.join(OUT_DIR, "model_fit.csv"), index=False)
print(fit.round(4).to_string())

# Do defenses act on it? Box count by pass probability (runs and passes), 2016-2025.
box = (df[df.defenders_in_box.notna()].assign(bin=lambda x: pd.cut(x.p_snap, BINS, right=False, labels=False))
       .groupby(["call", "bin"]).agg(n=("epa", "size"), box=("defenders_in_box", "mean"),
                                     heavy_box=("defenders_in_box", lambda s: (s >= 8).mean())).reset_index())
box["p_lo"] = BINS[box.bin]
box.to_csv(os.path.join(OUT_DIR, "box.csv"), index=False)
print(box.round(3).to_string())

# Team-season view: is a harder-to-read offense a better offense? Neutral early downs.
ed = df[(df.neutral == 1) & (df.down <= 2) & (df.season <= 2025)].copy()
ed["ll"] = -(ed.is_pass * np.log(ed.p_snap) + (1 - ed.is_pass) * np.log(1 - ed.p_snap))
ed["ll_base"] = -(ed.p_snap * np.log(ed.p_snap) + (1 - ed.p_snap) * np.log(1 - ed.p_snap))
ts = ed.groupby(["season", "posteam", "off_play_caller"]).agg(
    plays=("epa", "size"), pass_rate=("is_pass", "mean"), proe=("proe", "mean"),
    hit=("p_snap", lambda s: np.nan), epa=("epa", "mean"), r_epa=("r_epa", "mean"),
    surprise=("ll", "mean"), certainty=("ll_base", "mean")).reset_index()
hits = ed.assign(h=((ed.p_snap > .5) == ed.is_pass)).groupby(["season", "posteam"]).h.mean()
ts["hit"] = ts.set_index(["season", "posteam"]).index.map(hits)
ts = ts.sort_values(["posteam", "season"])
ts["next_r_epa"] = ts.groupby("posteam").r_epa.shift(-1)
ts.to_csv(os.path.join(OUT_DIR, "team_seasons.csv"), index=False)
print(ts[["hit", "surprise", "certainty", "proe", "r_epa", "next_r_epa"]].corr().round(3).to_string())
