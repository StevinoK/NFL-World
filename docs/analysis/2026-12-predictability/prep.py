"""Build the play table for the play-caller predictability study.

Inputs (set the folders with environment variables):
  PBP_DIR   nflverse play_by_play_<season>.parquet (or pbp_<season>.parquet), 2016-2026
  EXT_DIR   pbp_participation_<season>.parquet (nflverse, 2016-2025) saved as part_<season>.parquet,
            and all_playcallers.csv (github.com/samhoppen/NFL_public, data/all_playcallers.csv)
  OUT_DIR   where plays.parquet is written

One row per offensive call: regular-season snaps flagged pass or rush (dropbacks include sacks and scrambles,
runs exclude scrambles), penalties that wiped out a called play included, kneels, spikes and two-point tries out.
"""
import os, re, glob
import numpy as np, pandas as pd

PBP_DIR = os.environ.get("PBP_DIR", "data/pbp")
EXT_DIR = os.environ.get("EXT_DIR", "data/ext")
OUT_DIR = os.environ.get("OUT_DIR", "outputs/predictability")
YEARS = range(2016, 2027)

COLS = ["game_id", "season", "week", "season_type", "posteam", "defteam", "home_team", "play_id", "order_sequence",
        "fixed_drive", "play_type", "down", "ydstogo", "yardline_100", "goal_to_go", "qtr", "half_seconds_remaining",
        "game_seconds_remaining", "score_differential", "wp", "vegas_wp", "posteam_timeouts_remaining",
        "defteam_timeouts_remaining", "spread_line", "total_line", "pass", "rush", "qb_scramble", "qb_kneel", "qb_spike",
        "two_point_attempt", "shotgun", "no_huddle", "incomplete_pass", "complete_pass", "sack", "interception",
        "yards_gained", "penalty", "epa", "success", "first_down", "air_yards", "qb_dropback", "desc"]


def pbp_file(year):
    for name in (f"play_by_play_{year}.parquet", f"pbp_{year}.parquet"):
        path = os.path.join(PBP_DIR, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"no play-by-play file for {year} in {PBP_DIR}")


def personnel_counts(text):
    """'1 RB, 2 TE, 2 WR' or '1 C, 2 G, 1 QB, 1 RB, 2 T, 1 TE, 3 WR' -> (rb, te, wr, ol)."""
    if not isinstance(text, str) or not text:
        return (np.nan,) * 4
    n = {pos: int(k) for k, pos in re.findall(r"(\d+)\s+([A-Z]+)", text)}
    rb = n.get("RB", 0) + n.get("FB", 0)
    ol = n.get("OL", 0) + n.get("C", 0) + n.get("G", 0) + n.get("T", 0)
    return rb, n.get("TE", 0), n.get("WR", 0), (ol if ol else 5)


def load():
    frames = []
    for y in YEARS:
        df = pd.read_parquet(pbp_file(y))
        frames.append(df[[c for c in COLS if c in df.columns]])
    pbp = pd.concat(frames, ignore_index=True)
    pbp = pbp[pbp.season_type == "REG"]
    calls = pbp[((pbp["pass"] == 1) | (pbp["rush"] == 1)) & (pbp.qb_kneel != 1) & (pbp.qb_spike != 1)
                & (pbp.two_point_attempt != 1) & pbp.down.notna() & pbp.epa.notna()].copy()
    calls["is_pass"] = (calls["pass"] == 1).astype(int)
    calls = calls.sort_values(["game_id", "order_sequence", "play_id"]).reset_index(drop=True)

    # The previous call on the same drive, and how it went.
    g = calls.groupby(["game_id", "fixed_drive"], sort=False)
    calls["prev_pass"] = g.is_pass.shift(1)          # NaN = first call of the drive
    calls["prev_yards"] = g.yards_gained.shift(1)
    calls["prev_incomplete"] = g.incomplete_pass.shift(1)
    calls["prev_down"] = g.down.shift(1)
    calls["prev_ydstogo"] = g.ydstogo.shift(1)
    calls["prev_penalty"] = g.penalty.shift(1)
    calls["prev2_pass"] = g.is_pass.shift(2)
    calls["drive_call_n"] = g.cumcount()

    # Personnel and formation where charted (2016-2025).
    parts = []
    for y in YEARS:
        path = os.path.join(EXT_DIR, f"part_{y}.parquet")
        if os.path.exists(path):
            parts.append(pd.read_parquet(path, columns=["nflverse_game_id", "play_id", "offense_formation",
                                                        "offense_personnel", "defenders_in_box"]))
    part = pd.concat(parts, ignore_index=True).rename(columns={"nflverse_game_id": "game_id"})
    part["play_id"] = part.play_id.astype(float)
    calls["play_id"] = calls.play_id.astype(float)
    calls = calls.merge(part.drop_duplicates(["game_id", "play_id"]), on=["game_id", "play_id"], how="left")
    pc = np.array([personnel_counts(t) for t in calls.offense_personnel])
    calls[["n_rb", "n_te", "n_wr", "n_ol"]] = pc
    calls["formation"] = calls.offense_formation.replace({"SINGLEBACK": "UNDER CENTER", "I_FORM": "UNDER CENTER",
                                                          "JUMBO": "UNDER CENTER", "WILDCAT": "OTHER"})

    callers = pd.read_csv(os.path.join(EXT_DIR, "all_playcallers.csv"),
                          usecols=["game_id", "team", "off_play_caller", "head_coach"])
    calls = calls.merge(callers.rename(columns={"team": "posteam"}).drop_duplicates(["game_id", "posteam"]),
                        on=["game_id", "posteam"], how="left")

    calls["home"] = (calls.posteam == calls.home_team).astype(int)
    calls["neutral"] = ((calls.wp.between(0.2, 0.8)) & (calls.half_seconds_remaining > 120)
                        & (calls.qtr <= 4)).astype(int)
    # Pregame spread from the offense's side (+ = offense favoured).
    calls["off_spread"] = np.where(calls.home == 1, calls.spread_line, -calls.spread_line)
    return calls


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    plays = load()
    plays.drop(columns=["desc"]).to_parquet(os.path.join(OUT_DIR, "plays.parquet"), index=False)
    print(plays.shape, plays.groupby("season").size().to_dict())
    print("caller missing:", plays.off_play_caller.isna().mean().round(4),
          "personnel charted:", plays.n_rb.notna().mean().round(3))
