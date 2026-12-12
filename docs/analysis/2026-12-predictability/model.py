"""Out-of-sample pass probabilities at three levels of defensive knowledge, plus situational EPA baselines.

  p_sit    game state only (down, distance, field, clock, score, timeouts, spread)
  p_game   + the offense's tendencies from earlier games and the play-caller's last season,
             and the previous calls on this drive (what a defense knows before the offense breaks the huddle)
  p_snap   + shotgun, no-huddle, personnel and formation (what the defense sees at the snap)

Every prediction is leave-one-season-out. Expected EPA and success come from a game-state-only model that also
knows whether the play was a pass, so residuals hold the part of the result the situation does not explain.
Writes scored.parquet to OUT_DIR.
"""
import os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import log_loss, roc_auc_score

OUT_DIR = os.environ.get("OUT_DIR", "outputs/predictability")
SIT = ["down", "ydstogo", "yardline_100", "goal_to_go", "qtr", "half_seconds_remaining", "game_seconds_remaining",
       "score_differential", "wp", "posteam_timeouts_remaining", "defteam_timeouts_remaining", "home", "off_spread",
       "total_line"]
GAME = SIT + ["tend_off", "tend_off_n", "tend_short", "tend_caller_ly", "prev_pass", "prev_yards", "prev_incomplete",
              "prev_penalty", "prev2_pass", "drive_call_n"]
SNAP = GAME + ["shotgun", "no_huddle", "n_rb", "n_te", "n_wr", "n_ol", "form_code"]
SHRINK = 150  # plays of league-average prior on a team's running pass-rate-over-expected


def loso(df, feats, target, kind="clf", **kw):
    out = np.full(len(df), np.nan)
    for s in sorted(df.season.unique()):
        tr, te = df.season != s, df.season == s
        if kind == "clf":
            m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=48,
                                               min_samples_leaf=200, l2_regularization=1.0, random_state=0, **kw)
            m.fit(df.loc[tr, feats], df.loc[tr, target])
            out[te.values] = m.predict_proba(df.loc[te, feats])[:, 1]
        else:
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=32,
                                              min_samples_leaf=400, l2_regularization=1.0, random_state=0, **kw)
            m.fit(df.loc[tr, feats], df.loc[tr, target])
            out[te.values] = m.predict(df.loc[te, feats])
    return out


def prior_games_mean(df, mask, value, keys, n_shrink):
    """For each play: the shrunk mean of `value` over rows in `mask` from the same keys' earlier weeks."""
    tot = df[mask].groupby(keys + ["week"]).agg(s=(value, "sum"), n=(value, "size")).reset_index()
    tot = tot.sort_values(keys + ["week"])
    tot[["cs", "cn"]] = tot.groupby(keys)[["s", "n"]].cumsum()
    look = df[keys + ["week"]].reset_index()
    look = pd.merge_asof(look.sort_values("week"), tot[keys + ["week", "cs", "cn"]].sort_values("week"),
                         on="week", by=keys, allow_exact_matches=False).set_index("index").sort_index()
    cs, cn = look.cs.fillna(0).values, look.cn.fillna(0).values
    return cs / (cn + n_shrink), cn


if __name__ == "__main__":
    df = pd.read_parquet(os.path.join(OUT_DIR, "plays.parquet")).reset_index(drop=True)
    df["form_code"] = df.formation.map({"SHOTGUN": 0, "UNDER CENTER": 1, "PISTOL": 2, "EMPTY": 3, "OTHER": 4})
    df["total_line"] = df.total_line.astype(float)

    df["p_sit"] = loso(df, SIT, "is_pass")
    df["proe"] = df.is_pass - df.p_sit
    neutral = df.neutral == 1
    df["tend_off"], df["tend_off_n"] = prior_games_mean(df, neutral & (df.down <= 2), "proe", ["season", "posteam"], SHRINK)
    df["tend_short"], _ = prior_games_mean(df, neutral & (df.ydstogo <= 2) & (df.down >= 2), "proe",
                                           ["season", "posteam"], 40)
    ly = (df[neutral & (df.down <= 2)].groupby(["off_play_caller", "season"]).proe.mean().rename("tend_caller_ly")
          .reset_index().assign(season=lambda x: x.season + 1))
    df = df.merge(ly, on=["off_play_caller", "season"], how="left")

    df["p_game"] = loso(df, GAME, "is_pass")
    df["p_snap"] = loso(df, SNAP, "is_pass")

    # Situational expectations for the result, given the call.
    df["success"] = df.success.astype(float)
    df["exp_epa"] = loso(df, SIT + ["is_pass"], "epa", kind="reg")
    df["exp_succ"] = loso(df, SIT + ["is_pass"], "success", kind="clf")

    for col in ("p_sit", "p_game", "p_snap"):
        y, p = df.is_pass, df[col]
        print(f"{col:7s} logloss {log_loss(y, p):.4f}  AUC {roc_auc_score(y, p):.4f}  acc {((p > .5) == y).mean():.4f}"
              f"  | neutral early downs AUC {roc_auc_score(y[neutral & (df.down <= 2)], p[neutral & (df.down <= 2)]):.4f}")
    df.to_parquet(os.path.join(OUT_DIR, "scored.parquet"), index=False)
