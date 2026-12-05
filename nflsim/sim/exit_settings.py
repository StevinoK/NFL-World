"""In-game exit rates for the full-roster simulator: per team snap, by position, quarter and score margin.

Exits are measured as in nflsim.features.exits (a regular whose last snap came 8+ team snaps before the end) on
2021-25 play-by-play. Each cell's rate is shrunk toward its position-quarter rate with PRIOR_SNAPS of weight, since
blowout cells are thin. Usage:

    python -m nflsim.sim.exit_settings --inputs nflsim/artifacts/inputs --output <dir>/exits.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nflsim.features.exits import player_games, snap_order

SEASONS = (2021, 2025)
MARGIN_EDGES = [-99, -17, -9, 8, 16, 99]
MARGINS = ["trail17", "trail9", "close", "lead9", "lead17"]
PRIOR_SNAPS = 3000.0
# Which slotted players the simulator treats as regulars (the measured rates are per regular).
REGULAR_RANKS = {"QB": 1, "RB": 2, "WR": 3, "TE": 1}


def margin_bucket(margin: float) -> str:
    for upper, name in zip(MARGIN_EDGES[1:], MARGINS):
        if margin <= upper:
            return name
    return MARGINS[-1]


def hazards(pbp: pd.DataFrame, roster: pd.DataFrame) -> pd.DataFrame:
    plays = snap_order(pbp)
    games = player_games(plays, roster)
    regulars = games[games.regular].assign(stop=lambda g: np.where(g.exit, g["last"], g.snaps - 1))
    snaps = plays[["game_id", "posteam", "snap", "qtr", "score_differential"]].copy()
    snaps["qtr"] = snaps.qtr.clip(upper=4).astype(int)
    snaps["margin"] = pd.cut(snaps.score_differential, MARGIN_EDGES, labels=MARGINS)
    exposure = regulars[["game_id", "posteam", "player_id", "position", "first", "stop", "exit", "last"]].merge(snaps, on=["game_id", "posteam"])
    exposure = exposure[(exposure.snap >= exposure["first"]) & (exposure.snap <= exposure.stop)]
    exposure["event"] = exposure.exit & exposure.snap.eq(exposure["last"])
    cells = exposure.groupby(["position", "qtr", "margin"], observed=False).agg(snaps=("event", "size"), exits=("event", "sum")).reset_index()
    base = cells.groupby(["position", "qtr"]).agg(base_snaps=("snaps", "sum"), base_exits=("exits", "sum")).reset_index()
    cells = cells.merge(base, on=["position", "qtr"])
    base_rate = cells.base_exits / cells.base_snaps.clip(lower=1)
    cells["rate"] = (cells.exits + PRIOR_SNAPS * base_rate) / (cells.snaps + PRIOR_SNAPS)
    return cells


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, default=Path("nflsim/artifacts/inputs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pbp = pd.read_parquet(args.inputs / "pbp.parquet", columns=["game_id", "play_id", "posteam", "play_type", "qtr", "score_differential", "offense_players"])
    pbp = pbp[pbp.game_id.str[:4].astype(int).between(*SEASONS)]
    roster = pd.read_parquet(args.inputs / "roster.parquet", columns=["game_id", "player_id", "position"])
    cells = hazards(pbp, roster)
    rates = {position: {str(q): {m: float(frame.loc[(frame.qtr == q) & (frame.margin == m), "rate"].iloc[0]) for m in MARGINS}
                        for q in range(1, 5)} for position, frame in cells.groupby("position")}
    settings = {"seasons": list(SEASONS), "margin_edges": MARGIN_EDGES, "margins": MARGINS, "regular_ranks": REGULAR_RANKS,
                "rates": rates, "prior_snaps": PRIOR_SNAPS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(settings, indent=1))
    table = cells.pivot_table(index=["position", "qtr"], columns="margin", values="rate", observed=False) * 1000
    print("exits per 1000 regular snaps\n", table.round(2).to_string())


if __name__ == "__main__":
    main()
