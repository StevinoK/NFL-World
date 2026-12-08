"""DFS optimizer: DraftKings NFL Showdown entries against a field fitted to real contests, the way the NBA page works.

Slates, salaries, contests and payouts come from the DraftKings lobby; simulations from a Game Simulator run that has the
game; builds run on the PC as jobs (nflsim/jobs.py), so the page can be closed, or opened on the phone, while one runs.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import streamlit as st

from nflsim import jobs, ui
from nflsim.dashboard import remote
from nflsim.dashboard.runs import weekly_runs
from nflsim.dfs import draftkings as dk
from nflsim.dfs import showdown as sd
from nflsim.dfs.field_model import FieldModel, Slate as FieldSlate, enumerate_lineups, lineup_features, ownership, pool_players
from nflsim.dfs.contest import field_players
from nflsim.paths import ROOT

LOBBY = ROOT / "outputs" / "dfs" / "lobby"

ui.page("DFS Optimizer")


def money(x: float) -> str:
    return f"-${-x:,.2f}" if x < 0 else f"${x:,.2f}"


@st.cache_data(ttl=300, show_spinner="Reading the DraftKings lobby...")
def lobby():
    data = dk.lobby()
    try:
        dk.save_lobby(LOBBY, data)          # full contests leave the lobby before lock
    except (OSError, KeyError, ValueError):
        pass
    return dk.draft_groups(data), data


@st.cache_data(ttl=600, show_spinner="Getting salaries...")
def salaries(group: int) -> pd.DataFrame:
    return dk.salaries(group)


@st.cache_data(ttl=3600, show_spinner="Getting payouts...")
def payouts(contest_id: int) -> pd.DataFrame:
    return dk.payouts(contest_id)


@st.cache_data(ttl=600, show_spinner="Getting the public projections...")
def consensus(season: int, week: int, teams: tuple, day: str):
    return sd.consensus(season, week, teams, day)


@st.cache_data(ttl=120, show_spinner="Looking for Game Simulator runs with this game...")
def runs_for(teams: tuple, newest: float):
    """`newest` (the newest run's time) is only here so that a new run is found."""
    return sd.runs_with_game(weekly_runs(), teams)


@st.cache_resource(max_entries=6, show_spinner="Matching salaries to the simulations...")
def slate(group: int, label: str, run: str, game: str, blend: float, run_at: float, day: str):
    """`run_at` (when the run was written) is only here so that a new run of the same name is a new slate."""
    raw = salaries(group)
    season, week = sd.run_week(Path(run), game)
    cons, sources = consensus(season, week, sd.game_teams(raw), day)
    return sd.load_slate(group, label, raw, Path(run), game, cons, sources, blend)


@st.cache_resource(max_entries=6)
def field_ownership(S: sd.Slate) -> pd.DataFrame:
    """The field model's expected CPT and FLEX ownership for each player (short_name)."""
    model = FieldModel.load(sd.FIELD_MODEL)
    pool = pool_players(field_players(S.prices, S.field_mean, S.favored), model.pool)
    fs = FieldSlate("upcoming", pool)
    fs.lineups = enumerate_lineups(pool)
    fs.features = lineup_features(pool, fs.lineups)
    return ownership(fs, model.probabilities(fs)).set_index("player_id")[["cpt", "flex"]]


@st.cache_resource(max_entries=4, show_spinner="Loading the built entries...")
def built(folder: str):
    return jobs.Job(Path(folder)).result()


groups, data = lobby()
with st.sidebar:
    ui.section("Slate")
    if groups.empty:
        st.warning("DraftKings lists no NFL Showdown slates right now.")
        st.stop()
    entries_file, kept_at = remote.entries_file(
        "DKEntries.csv (optional)", "nfl_dkentries",
        help="Your entries from DraftKings (Lineups > Upcoming > Edit Entries > Download CSV). The draft group and how "
             "many entries to build in each contest are read from it, and the filled file is offered after building.")
    if kept_at:
        st.caption(f"Using the file uploaded at {remote.clock(kept_at)}.")
        if st.button("Forget it", key="forget_entries"):
            remote.forget("nfl_dkentries")
            st.rerun()
    entries = dk.read_entries(entries_file) if entries_file is not None else None
    held = (entries.groupby("Contest ID").size().rename(lambda c: int(c)) if entries is not None and len(entries)
            else pd.Series(dtype=int))
    label = {r.group: f"{r.label} ({r.start:%a %I:%M %p})" for r in groups.itertuples()}
    saved = dk.saved_lobby(LOBBY)
    hits = ({gr: len(held.index.intersection([*dk.contests(gr, data).contest_id, *saved.contest_id[saved.group == gr]]))
             for gr in label} if len(held) else {})
    best = max(hits, key=hits.get) if hits and max(hits.values()) > 0 else None
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    upcoming = groups.group[groups.start > now]           # without an entries file: the next slate to lock
    default = best if best is not None else int(upcoming.iloc[0]) if len(upcoming) else int(groups.group.iloc[0])
    group = st.selectbox("Draft group", list(label), format_func=label.get, index=list(label).index(default))
    if len(held) and best is None:
        st.warning("None of the file's contests are in today's Showdown lobby.")
    g = groups.set_index("group").loc[group]
    raw = salaries(int(group))
    teams = sd.game_teams(raw)
    runs_all = weekly_runs()
    found = runs_for(teams, sd.run_time(runs_all[0]) if runs_all else 0.0)
    if not found:
        st.warning(f"No Game Simulator run has {teams[0]} @ {teams[1]} yet: simulate this week's games (Full week) or "
                   "this game on the Game Simulator page, then come back.")
        st.stop()
    pick = st.selectbox("Simulations from", range(len(found)),
                        format_func=lambda i: f"{found[i][0].name} ({remote.clock(sd.run_time(found[i][0]))}, "
                                              f"{pd.Timestamp(sd.run_time(found[i][0]), unit='s'):%b %d})")
    run, game = found[pick]
    if st.button("Reload projections", help="Get the salaries and the public projections again. Entries already built "
                                            "stay as built."):
        salaries.clear()
        consensus.clear()
        slate.clear()
    ui.section("Build")
    blend = st.slider("Weight on our simulations", 0.0, 1.0, sd.BLEND, 0.05,
                      help="Each player's mean is this share ours and the rest the consensus (the mean of RotoWire's "
                           "Showdown projections, DailyFantasyFuel, Sleeper and ESPN, whichever answer); spreads, "
                           "correlations and who plays stay ours. Unlike the NBA page's weight, 0.5 is not fitted on "
                           "past slates.")
    generator = st.radio("Lineup generator", list(sd.GENERATORS), format_func=sd.GENERATORS.get,
                         help="As on the NBA page. Hedged (the default): half the candidates as below, half built the "
                              "same way under projections each moved by a fresh 3.7-point error, so some don't lean on "
                              "the values we may have wrong. Beat the top: lineups trading off mean, variance and "
                              "covariance with the drawn fields' first-place, top 0.1% and top 1% scores; Showdown "
                              "lineups can all be listed, so each is the exact best one. Best per simulation: the best "
                              "lineup in single simulated worlds.")
    n_cand = st.select_slider("Candidate lineups", [60, 120, 200, 300, 500], value=200,
                              help="At least twice the entries are built, since no lineup is entered twice.")
    objective = st.radio("Objective", ["omega", "cash"], horizontal=True,
                         help="omega: portfolio gains over losses at zero profit; cash: expected profit")
    slates = st.select_slider("Omega over slates", [1, 5, 20, 100], value=20, disabled=objective != "omega",
                              help="Score omega on the total over this many independent slates like this one, not one "
                                   "alone. One slate lets the draft chase lineups that won big in a few simulations; "
                                   "20 is the NBA page's default, where it scored 7.5 points more ROI on simulations the "
                                   "draft didn't see. Not yet checked on NFL contests.")
    with st.expander("More settings"):
        salary_floor = st.number_input("Salary floor", 30_000, 50_000, sd.SALARY_FLOOR, 500,
                                       help="Our lineups spend at least this much.")

if not sd.FIELD_MODEL.exists():
    st.error("No field model yet: python -m nflsim.dfs.field_model")
    st.stop()
S = slate(int(group), g.label, str(run), game, blend, sd.run_time(run), str(g.start.date()))
P = S.players
ui.header("DFS optimizer", "DraftKings Showdown entries against a field fitted to real NFL contests",
          {"Slate": g.label, "Players": len(P), "Simulated": int(S.matched.sum()), "Sims": len(S.sims),
           "Run": Path(S.run).name,
           "Sims run": f"{pd.Timestamp(S.run_at, unit='s', tz='UTC').tz_convert('America/New_York'):%b %d, %I:%M %p} ET"},
          eyebrow="DFS")

own = field_ownership(S)
key = P.short_name
pt = pd.DataFrame({"Player": P.Name, "Team": P.TeamAbbrev, "Pos": P.Position, "Salary": P.Salary, "CPT salary": P.cpt_salary,
                   "Mean": key.map(S.mean), "Ours": key.map(S.ours), "Consensus": key.map(S.consensus),
                   "10%": key.map(S.sims.quantile(0.1)), "90%": key.map(S.sims.quantile(0.9)),
                   "Value": key.map(S.mean) / (P.Salary / 1000), "Field CPT": key.map(own.cpt).fillna(0.0),
                   "Field FLEX": key.map(own.flex).fillna(0.0), "DK avg": P.AvgPointsPerGame,
                   "Status": P.get("Status", pd.Series("", index=P.index)).fillna(""),
                   "Simulated": np.where(key.map(S.matched), "yes", "no")})
with st.expander(f"Player pool ({int(S.matched.sum())} of {len(P)} simulated)", expanded=False):
    st.dataframe(ui.styled_frame(pt.sort_values("Mean", ascending=False),
                                 {"Salary": "${:,.0f}", "CPT salary": "${:,.0f}", "Mean": "{:.1f}", "Ours": "{:.1f}",
                                  "Consensus": "{:.1f}", "10%": "{:.1f}", "90%": "{:.1f}", "Value": "{:.2f}",
                                  "Field CPT": "{:.1%}", "Field FLEX": "{:.1%}", "DK avg": "{:.1f}"}),
                 hide_index=True, use_container_width=True, height=420)
    st.caption(f"Mean and percentiles: our simulated DraftKings points ({Path(S.run).name}) blended with the consensus "
               f"from {', '.join(S.sources) or 'no source (ours alone)'}; 0 for players we didn't simulate or DraftKings "
               f"lists as Out. Ours: our simulations' mean before blending. Field CPT / FLEX: the field model's "
               f"predicted ownership, fed the crowd's projections (the consensus and 65% of the way to our blended "
               f"means; each world's field also sees part of our errors) and {S.favored} as the favorite (our "
               f"simulations' pick). DK avg: "
               "DraftKings' season average, for reference.")

ui.section("Contests")
cl = dk.contests(int(group), data)
full = saved[(saved.group == group) & saved.contest_id.isin(held.index) & ~saved.contest_id.isin(cl.contest_id)]
if len(full):
    cl = pd.concat([full.drop(columns="group").assign(entered=full["size"]), cl], ignore_index=True)
if cl.empty:
    st.info("No contests listed for this draft group.")
    st.stop()
builds = [j for j in jobs.recent("build") if j.ok and j.meta.get("group") == int(group) and j.result_path.exists()]
before = pd.Series({int(k): v for k, v in builds[0].meta["entries"].items()}, dtype=int) if builds else pd.Series(dtype=int)
cl = cl.assign(ours=cl.contest_id.map(held if len(held) else before).fillna(0).astype(int))     # else as last built
if len(held):
    missing = held.index.difference(cl.contest_id)
    st.caption(f"From the entries file: {int(held.reindex(cl.contest_id).fillna(0).sum())} entries in "
               f"{int(cl.contest_id.isin(held.index).sum())} contests of this draft group"
               + (f"; full, so no longer in the lobby: {', '.join(full.name)}" if len(full) else "")
               + (f"; {len(missing)} contest(s) in the file aren't in it ({', '.join(map(str, missing))})."
                  if len(missing) else "."))
by_id = cl.set_index("contest_id")
added = st.multiselect("Set entries in", by_id.index, key=f"added_{group}", placeholder="Search contests", max_selections=10,
                       format_func=lambda c: f"${by_id.entry_fee[c]:,.2f} {by_id['name'][c]} ({by_id['size'][c]:,.0f})")
set_to = {c: st.number_input("Entries: " + by_id["name"][c].replace("$", r"\$"), 0, value=max(1, int(by_id.ours[c])), key=f"n_{c}") for c in added}
edited = st.data_editor(cl[["ours", "entry_fee", "name", "size", "entered", "max_per_user", "prizes", "contest_id"]],
                        column_config={"ours": st.column_config.NumberColumn("Our entries", min_value=0, step=1),
                                       "entry_fee": st.column_config.NumberColumn("Fee", format="$%.2f"),
                                       "prizes": st.column_config.NumberColumn("Prizes", format="$%d"),
                                       "contest_id": st.column_config.NumberColumn("Contest", format="%d")},
                        disabled=["name", "entry_fee", "size", "entered", "max_per_user", "prizes", "contest_id"],
                        hide_index=True, use_container_width=True, height=300, key=f"contests_{group}")
edited["ours"] = edited.contest_id.map(set_to).fillna(edited.ours).astype(int)       # the boxes above win over the table
chosen = edited[edited.ours > 0]
if len(chosen):
    st.caption(f"{int(chosen.ours.sum())} entries in {len(chosen)} contest(s), "
               f"{money(float((chosen.ours * chosen.entry_fee).sum()))} in fees.")
too_many = chosen[chosen.ours > chosen.max_per_user]
if len(too_many):
    st.warning(f"More entries than allowed in {', '.join(too_many.name)}.")

if st.button("Build entries", type="primary", disabled=chosen.empty or len(too_many) > 0 or jobs.running("build") is not None,
             help="Runs on the PC: this page can be closed and opened again, here or on another device."):
    contests = [{"contest_id": int(r.contest_id), "name": r.name, "entry_fee": r.entry_fee, "size": int(r.size),
                 "entries": int(r.ours), "payouts": payouts(int(r.contest_id))} for r in chosen.itertuples()]
    jobs.start("build", f"Build {int(chosen.ours.sum())} entries, {g.label}", ["nflsim.dfs.job", "build", "{job}"],
               {"group": int(group), "run": str(run), "entries": {str(c["contest_id"]): c["entries"] for c in contests}},
               {"slate": S, "contests": contests, "n_cand": n_cand, "objective": objective, "slates": slates, "generator": generator,
                "salary_floor": int(salary_floor), "run_at": S.run_at})
    st.rerun()
remote.panel("build")

if builds:
    ui.section("Entries")
    job = builds[0]
    if len(builds) > 1:
        job = st.selectbox("Build", builds, format_func=lambda j: f"{remote.clock(j.started)}: {sum(j.meta['entries'].values())} entries")
    res = built(str(job.folder))
    plan, B = res["plan"], res["slate"]                  # the slate these entries were built on
    st.caption(f"Built at {remote.clock(job.ended)} on {Path(B.run).name} (simulations of {remote.clock(res['run_at'])}), "
               f"weight on ours {B.blend:.2f}; {plan.lineups:,} valid lineups, {plan.candidates:,} candidates "
               f"({sd.GENERATORS.get(getattr(plan, 'generator', ''), 'mean plus spread')}).")
    short = sum(c["entries"] for c in plan.contests) - sum(len(L) for L in plan.chosen)
    if short > 0:
        st.warning(f"{short} entries left empty: each lineup is entered once on the slate. Build with more candidates.")
    if B.run != S.run or res["run_at"] != S.run_at:
        st.warning("These entries were built on other simulations than the ones loaded now. Build again to use these.")
    elif B.blend != S.blend:
        st.warning("These entries were built with another weight on our simulations. Build again to use this one.")
    total_fee = sum(c["entry_fee"] * c["entries"] for c in plan.contests)
    port = sum(p.sum(axis=0) for p in plan.profit_test if len(p))
    c = st.columns(4)
    c[0].metric("Entry fees", money(total_fee))
    c[1].metric("Expected profit", money(float(np.mean(port))), "held-out worlds" if getattr(plan, "worlds", 0) else "held-out simulations",
                delta_color="off")
    c[2].metric("Chance of profit", ui.percent(float((port > 0).mean())))
    c[3].metric("Return on fees", ui.percent(float(np.mean(port)) / total_fee if total_fee else np.nan))
    if len(port) > 5 and total_fee:
        top = np.sort(port)[::-1]
        st.caption((f"Expected profit {money(float(np.mean(port)))} ± {money(float(port.std(ddof=1) / np.sqrt(len(port))))} "
                    f"(standard error over {len(port)} held-out simulations); the 5 best simulations carry "
                    f"{money(float(top[:5].sum() / len(port)))} of it, the return on fees without them is "
                    f"{ui.percent(float(top[5:].mean()) / total_fee)}. Tournament profit is mostly rare big wins.")
                   .replace("$", r"\$"))
    rows, uploads = [], {}
    for con, L, prof in zip(plan.contests, plan.chosen, plan.profit_test):
        t = sd.lineup_table(B, L)
        t.insert(0, "Contest", con["name"])
        t["Profit"] = prof.mean(axis=1) if len(prof) else []
        t["Cash rate"] = (prof > -con["entry_fee"] + 1e-9).mean(axis=1) if len(prof) else []
        rows.append(t)
        uploads[str(con["contest_id"])] = sd.dk_ids(B, L)
    T = pd.concat(rows, ignore_index=True)
    st.dataframe(ui.styled_frame(T, {"salary": "${:,.0f}", "mean": "{:.1f}", "Profit": "${:+,.2f}", "Cash rate": "{:.1%}"},
                                 {"Profit": (0, max(1.0, float(np.abs(T.Profit).max())))}),
                 hide_index=True, use_container_width=True)
    if getattr(plan, "worlds", 0):
        st.caption(f"Profit and cash rate per entry come from the half of the simulations that didn't choose the "
                   f"lineups. A field of each contest's full size is drawn for every one of {plan.worlds} worlds, from a "
                   "crowd that knows part of what our projections get wrong in that world (dfs/worlds.py, the NBA "
                   "page's method and its constants: not yet fitted to NFL contests).")
    else:
        st.caption("Profit and cash rate per entry come from the half of the simulations that didn't choose the lineups, "
                   "against a field that sees only the consensus, so this profit is too high: a ranking, not a forecast.")
    names = dict(zip(B.prices.ID.astype(int), B.prices.Name))
    plain = pd.DataFrame([dict(contest_id=k, **{("CPT" if i == 0 else f"FLEX{i}"): pid for i, pid in enumerate(L)})
                          for k, v in uploads.items() for L in v])
    st.download_button("Lineups (DraftKings ids)", plain.to_csv(index=False), "lineups.csv", "text/csv")
    if entries is None:
        up, _ = remote.entries_file("DKEntries.csv from DraftKings, to fill with these lineups", "nfl_dkentries",
                                    key="entries_after")
        entries = dk.read_entries(up) if up is not None else None
    if entries is not None:
        filled = dk.fill_entries(entries, uploads, names)
        n_built = {k: len(v) for k, v in uploads.items()}
        have = entries.groupby("Contest ID").size()
        short = {k: (n, int(have.get(k, 0))) for k, n in n_built.items() if int(have.get(k, 0)) < n}
        if short:
            st.warning("Fewer entries in the file than lineups built; the extra lineups are left out: "
                       + "; ".join(f"contest {k}: {n} built, {h} entries" for k, (n, h) in short.items()))
        st.download_button("Filled DKEntries.csv", filled.to_csv(index=False), "DKEntries_filled.csv", remote.CSV,
                           type="primary")
        remote.by_hand(filled, {int(i): (t, int(s)) for i, t, s in zip(B.prices.ID, B.prices.TeamAbbrev, B.prices.Salary)})
    with st.expander("Field ownership in the drawn fields"):
        F = plan.field_own.assign(Player=lambda f: f.short_name.map(B.players.set_index("short_name").Name))
        ours_share = pd.Series([B.prices.short_name.iloc[r] for L in plan.chosen for row in L for r in row]).value_counts()
        n_ours = sum(len(L) for L in plan.chosen)
        F["Ours"] = F.short_name.map(ours_share).fillna(0) / max(n_ours, 1)
        st.dataframe(ui.styled_frame(F[["Player", "cpt", "flex", "Ours"]].sort_values("flex", ascending=False),
                                     {"cpt": "{:.1%}", "flex": "{:.1%}", "Ours": "{:.1%}"}),
                     hide_index=True, use_container_width=True,
                     column_config={"cpt": "Field CPT", "flex": "Field FLEX", "Ours": "Our entries"})
