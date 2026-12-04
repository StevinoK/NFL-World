"""Build play sequences and pregame context for the autoregressive sequence model.

One event per regular-season snap that matters for the box score: runs, scrambles, kneels, dropbacks (pass or sack),
spikes, pre-snap/no-play penalties, punts and field goals. Kickoffs, extra points and two-point tries are handled by
the simulator's rules instead. Each event records the game state at the snap and what happened, factorized the way
the model samples it: type, who (the offense's slot: QB1, RB1-3, WR1-4, TE1-3, other, none), whether QB1 threw,
result, yards and clock used.

Pregame context for each team-game reuses the top-down prototype's estimates (team means, EPA strength, player
roles and slots), all computed from games before each week.

    python build.py --data <parquet dir> --output <dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "topdown"))
import data as d  # noqa: E402
import estimates as e  # noqa: E402
import sim as td  # noqa: E402

FIRST_SEASON, LAST_SEASON = 2012, 2026      # 2012 only warms up the estimates
FIT_BEFORE = 2025                            # regression means and role priors use seasons before this
TYPES = ["run", "scramble", "kneel", "pass", "sack", "spike", "penalty", "punt", "fg"]
SLOTS = ["QB1", "RB1", "RB2", "RB3", "WR1", "WR2", "WR3", "WR4", "TE1", "TE2", "TE3"]
OTHER, NONE = len(SLOTS), len(SLOTS) + 1     # who classes 11 and 12
RESULTS = ["none", "complete", "incomplete", "interception", "interception_td", "fumble_lost", "fumble_td",
           "fg_made", "fg_missed", "return_td"]
YARDS_MIN, YARDS_MAX = -15, 99
CLOCK_BIN, CLOCK_BINS = 4, 16                # seconds per bin; the last bin is 60+
ROLE_FEATURES = ["target_share", "carry_share", "catch_rate", "yards_per_rec", "td_per_target", "yards_per_carry", "td_per_carry"]
ROLE_SCALE = np.array([1, 1, 1, 0.1, 10, 0.25, 10])
STRENGTH = ["off_epa", "off_successes", "off_pass_epa", "def_epa", "def_successes", "def_pass_epa"]
EVENT_COLUMNS = ["play_id", "order_sequence", "game_id", "season", "week", "season_type", "posteam", "defteam", "home_team",
                 "play_type", "qb_scramble", "qb_kneel", "qb_spike", "sack", "two_point_attempt", "pass_attempt", "rush_attempt",
                 "down", "ydstogo", "yardline_100", "game_seconds_remaining", "half_seconds_remaining", "qtr",
                 "score_differential", "yards_gained", "passer_player_id", "rusher_player_id", "receiver_player_id",
                 "complete_pass", "interception", "fumble_lost", "return_touchdown", "td_team", "field_goal_result",
                 "kick_distance", "return_yards", "touchback", "penalty", "penalty_team", "penalty_yards", "punt_blocked"]


def team_context(means, slots, train):
    """Per (game_id, team): 17 team features (mean / league mean for 11 stats, standardized strength) and 8
    features for each of the 11 slots (scaled roles and a present flag)."""
    frame = means.copy()
    league = frame.loc[train, [f"mu_{s}" for s in d.TEAM_STATS]].mean()
    team = pd.DataFrame({f"t_{s}": frame[f"mu_{s}"] / league[f"mu_{s}"] for s in d.TEAM_STATS})
    for column in STRENGTH:
        values = frame[column]
        team[f"t_{column}"] = (values - values[train].mean()) / values[train].std()
    team[["game_id", "team"]] = frame[["game_id", "team"]]
    wide = slots.set_index(["game_id", "team", "slot"])[ROLE_FEATURES].unstack("slot")
    parts = []
    for slot in SLOTS:
        block = wide.xs(slot, axis=1, level="slot") if slot in wide.columns.get_level_values("slot") else pd.DataFrame(index=wide.index)
        block = block.reindex(columns=ROLE_FEATURES)
        present = block.notna().all(axis=1).astype(float)
        scaled = block.fillna(0.0).to_numpy() * ROLE_SCALE
        parts.append(pd.DataFrame(np.column_stack([scaled, present]), index=wide.index,
                                  columns=[f"{slot}_{f}" for f in [*ROLE_FEATURES, "present"]]))
    players = pd.concat(parts, axis=1).reset_index()
    return team.merge(players, on=["game_id", "team"], how="left").fillna(0.0)


def events(pbp, slot_ids, qb1):
    rows = pbp[pbp.season_type.eq("REG") & pbp.two_point_attempt.ne(1)].copy()
    rows = rows[rows.play_type.isin(["run", "pass", "no_play", "punt", "field_goal", "qb_kneel", "qb_spike"])]
    rows = rows[~(rows.play_type.eq("no_play") & rows.penalty.ne(1))]
    rows = rows[rows.posteam.notna() & rows.yardline_100.notna() & rows.game_seconds_remaining.notna()]
    for column in ("posteam", "defteam", "home_team"):
        rows[column] = rows[column].map(d.team)
    rows = rows.sort_values(["game_id", "order_sequence", "play_id"]).reset_index(drop=True)
    kind = np.select(
        [rows.play_type.eq("qb_kneel"), rows.play_type.eq("qb_spike"), rows.play_type.eq("no_play"),
         rows.play_type.eq("punt"), rows.play_type.eq("field_goal"),
         rows.play_type.eq("run") & rows.qb_scramble.eq(1), rows.play_type.eq("run"),
         rows.play_type.eq("pass") & rows.sack.eq(1), rows.play_type.eq("pass")],
        ["kneel", "spike", "penalty", "punt", "fg", "scramble", "run", "sack", "pass"], default="drop")
    rows["type"] = kind
    rows = rows[rows.type.ne("drop")].reset_index(drop=True)
    out = pd.DataFrame({"game_id": rows.game_id, "season": rows.season, "week": rows.week,
                        "offense": rows.posteam, "home": (rows.posteam == rows.home_team).astype(np.int8),
                        "type": rows.type.map({t: i for i, t in enumerate(TYPES)}).astype(np.int8)})
    # State at the snap.
    out["down"] = rows.down.fillna(1).clip(1, 4).astype(np.int8)
    out["togo"] = rows.ydstogo.fillna(10).clip(1, 99)
    out["yardline"] = rows.yardline_100.clip(1, 99)
    out["clock"] = rows.game_seconds_remaining.clip(0, 3600)
    out["ot"] = rows.qtr.ge(5).astype(np.int8)
    out["second_half"] = rows.qtr.ge(3).astype(np.int8)
    out["score_diff"] = rows.score_differential.fillna(0.0)
    # Who: the slot of the rusher or target, other, or none.
    key = list(zip(rows.game_id, rows.posteam))
    def slot_of(player_column):
        ids = rows[player_column].to_numpy()
        return np.array([slot_ids.get((g, t), {}).get(p, OTHER) if isinstance(p, str) else NONE for (g, t), p in zip(key, ids)], dtype=np.int8)
    rusher, receiver = slot_of("rusher_player_id"), slot_of("receiver_player_id")
    who = np.full(len(rows), NONE, dtype=np.int8)
    rushing = rows.type.isin(["run", "scramble", "kneel"]).to_numpy()
    who[rushing] = rusher[rushing]
    passing = rows.type.eq("pass").to_numpy()
    who[passing] = receiver[passing]
    out["who"] = who
    starter = np.array([qb1.get(k) for k in key], dtype=object)
    out["qb1_threw"] = (rows.passer_player_id.to_numpy() == starter).astype(np.int8)
    # Result.
    defense_td = rows.return_touchdown.eq(1) | (rows.td_team.notna() & rows.td_team.map(d.team).ne(rows.posteam))
    result = np.select(
        [rows.type.eq("pass") & rows.interception.eq(1) & defense_td, rows.type.eq("pass") & rows.interception.eq(1),
         rows.type.eq("pass") & rows.complete_pass.eq(1), rows.type.isin(["pass", "spike"]),
         rows.type.isin(["run", "scramble", "kneel", "sack"]) & rows.fumble_lost.eq(1) & defense_td,
         rows.type.isin(["run", "scramble", "kneel", "sack"]) & rows.fumble_lost.eq(1),
         rows.type.eq("fg") & rows.field_goal_result.eq("made"), rows.type.eq("fg"),
         rows.type.eq("punt") & rows.return_touchdown.eq(1)],
        ["interception_td", "interception", "complete", "incomplete", "fumble_td", "fumble_lost", "fg_made", "fg_missed", "return_td"],
        default="none")
    out["result"] = pd.Series(result).map({r: i for i, r in enumerate(RESULTS)}).astype(np.int8)
    # Yards: gain for plays, signed penalty yards for the offense, net punt yards.
    gained = rows.yards_gained.fillna(0.0)
    penalty = rows.penalty_yards.fillna(0.0) * np.where(rows.penalty_team.map(d.team).eq(rows.posteam), -1, 1)
    net_punt = np.where(rows.touchback.eq(1), rows.yardline_100 - 20, rows.kick_distance.fillna(40) - rows.return_yards.fillna(0))
    yards = np.select([rows.type.eq("penalty"), rows.type.eq("punt")], [penalty, net_punt], default=gained)
    yards = np.minimum(np.clip(yards, YARDS_MIN, YARDS_MAX), rows.yardline_100.to_numpy())
    has_yards = rows.type.isin(["run", "scramble", "kneel", "sack", "penalty", "punt"]) | (rows.type.eq("pass") & rows.complete_pass.eq(1))
    out["yards"] = np.where(has_yards, yards, 0).astype(np.int16)
    out["has_yards"] = has_yards.astype(np.int8)
    # Clock used: time to the next event in the same game and half (the end of the half for the last one).
    clock = rows.game_seconds_remaining.to_numpy(float)
    same_game = rows.game_id.eq(rows.game_id.shift(-1)).to_numpy()
    half_end = np.where(rows.qtr.le(2), 1800.0, np.where(rows.qtr.le(4), 0.0, 0.0))
    next_clock = np.where(same_game, rows.game_seconds_remaining.shift(-1).fillna(0).to_numpy(float), half_end)
    next_clock = np.where(next_clock < half_end, half_end, next_clock)
    next_clock = np.where(rows.qtr.ge(5).to_numpy() != rows.qtr.shift(-1).fillna(0).ge(5).to_numpy(), half_end, next_clock)
    used = np.clip(clock - next_clock, 0, None)
    out["clock_bin"] = np.minimum(used // CLOCK_BIN, CLOCK_BINS - 1).astype(np.int8)
    return out


def kickoff_starts(pbp):
    """Per season: the receiving team's yardline_100 on the first snap after each kickoff, and the kickoff return
    TD rate (for the simulator's kickoffs)."""
    rows = pbp[pbp.season_type.eq("REG")].sort_values(["game_id", "order_sequence", "play_id"])
    kicks = rows.play_type.eq("kickoff").to_numpy()
    nxt = rows.shift(-1)
    take = kicks & nxt.play_type.isin(["run", "pass", "no_play", "qb_kneel", "punt", "field_goal"]).to_numpy() & (nxt.game_id == rows.game_id).to_numpy()
    starts = pd.DataFrame({"season": rows.season[take].to_numpy(), "start": nxt.yardline_100[take].to_numpy()})
    td_rate = rows[kicks].groupby("season").return_touchdown.mean()
    return starts.dropna(), td_rate


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    seasons = range(FIRST_SEASON, LAST_SEASON + 1)
    pbp = pd.concat([pd.read_parquet(args.data / f"pbp_{s}.parquet") for s in seasons], ignore_index=True)
    rows = d.plays(pbp[d.PBP_COLUMNS])
    schedule = d.schedule(args.data, seasons)
    teams = d.team_games(rows, schedule).sort_values(["season", "week", "game_id", "home"]).reset_index(drop=True)
    roster = d.rosters(args.data, seasons, schedule)
    players = d.player_games(rows, roster, teams)
    fit = teams.season.between(FIRST_SEASON + 1, FIT_BEFORE - 1)
    means = e.regression_means(teams, fit)
    roles = e.player_roles(players, players.season.between(FIRST_SEASON + 1, FIT_BEFORE - 1))
    keep = teams[teams.season > FIRST_SEASON]
    slots = td.slots(roster, roles, keep)
    context = team_context(means[means.season > FIRST_SEASON].reset_index(drop=True), slots,
                           means[means.season > FIRST_SEASON].season.lt(FIT_BEFORE).to_numpy())
    slot_ids = {key: dict(zip(group.player_id, group.slot.map({s: i for i, s in enumerate(SLOTS)})))
                for key, group in slots.groupby(["game_id", "team"])}
    qb1 = dict(zip(zip(teams.game_id, teams.team), teams.qb1))
    ev = events(pbp[pbp.season > FIRST_SEASON][EVENT_COLUMNS], slot_ids, qb1)
    ev = ev[ev.game_id.isin(context.game_id)].reset_index(drop=True)
    starts, td_rate = kickoff_starts(pbp)
    ev.to_parquet(args.output / "events.parquet")
    context.to_parquet(args.output / "context.parquet")
    slots.to_parquet(args.output / "slots.parquet")
    teams.to_parquet(args.output / "teams.parquet")
    starts.to_parquet(args.output / "kickoff_starts.parquet")
    td_rate.rename("kick_return_td").reset_index().to_parquet(args.output / "kickoff_td.parquet")
    print(f"{len(ev):,} events in {ev.game_id.nunique():,} games; context {context.shape}")
    print(ev.groupby("season").game_id.nunique().to_dict())
    print((ev.groupby("game_id").size()).describe().round(1).to_dict())
    print(pd.Series(ev.type).map(dict(enumerate(TYPES))).value_counts().to_dict())
    print(pd.Series(ev.who).value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
