"""DraftKings NFL slates, salaries, contests and payouts, from the public pages the DraftKings site itself uses.

- `draft_groups()`: the lobby's Showdown Captain Mode draft groups (one game each).
- `contests(group)`: the lobby's contests for a draft group (entry fee, size, entries per user, total prizes).
- `salaries(group)`: the draft group's player pool, the same file as DKSalaries.csv.
- `payouts(contest_id)`: the prize table, parsed from the contest details page.
- `read_entries` / `fill_entries`: a DKEntries.csv downloaded from DraftKings, and the same file filled with our
  lineups (player "Name (ID)" by slot) for upload.

Ported from the NBA repo (nbasim/dfs/draftkings.py). api.draftkings.com answers scripted requests with 403, so only
www.draftkings.com pages are used.
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import pandas as pd
import requests

WWW = "https://www.draftkings.com"
HEADERS = {"User-Agent": "Mozilla/5.0"}
SHOWDOWN = 96                     # NFL Showdown Captain Mode (Classic is 1)
GAME_TYPES = {SHOWDOWN: "Showdown"}
SHOWDOWN_SLOTS = ["CPT", "FLEX", "FLEX", "FLEX", "FLEX", "FLEX"]
SALARY_CAP = 50_000


def _get(path: str, **params) -> requests.Response:
    r = requests.get(WWW + path, params=params, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r


def lobby() -> dict:
    return _get("/lobby/getcontests", sport="NFL").json()


def draft_groups(data: dict | None = None) -> pd.DataFrame:
    """Showdown draft groups: id, game type, games, start (ET), label ("HOU @ PIT")."""
    data = data or lobby()
    rows = []
    for g in data["DraftGroups"]:
        if g["GameTypeId"] not in GAME_TYPES:
            continue
        rows.append({"group": g["DraftGroupId"], "game_type": GAME_TYPES[g["GameTypeId"]], "game_type_id": g["GameTypeId"],
                     "games": g["GameCount"], "start": pd.Timestamp(g["StartDateEst"]),
                     "label": (g.get("ContestStartTimeSuffix") or "").strip(" ()")})
    columns = ["group", "game_type", "game_type_id", "games", "start", "label"]
    return pd.DataFrame(rows, columns=columns).sort_values(["start", "label"]).reset_index(drop=True)


def contests(group: int, data: dict | None = None) -> pd.DataFrame:
    data = data or lobby()
    rows = [{"contest_id": c["id"], "name": c["n"], "entry_fee": float(c["a"]), "size": int(c["m"]),
             "entered": int(c["nt"]), "max_per_user": int(c["mec"]), "prizes": float(c["po"])}
            for c in data["Contests"] if c["dg"] == group]
    cols = ["contest_id", "name", "entry_fee", "size", "entered", "max_per_user", "prizes"]
    return pd.DataFrame(rows, columns=cols).sort_values("prizes", ascending=False).reset_index(drop=True)


def save_lobby(root: Path, data: dict | None = None) -> None:
    """Keep each listed slate and its contests in {root}/{start date}/dk_lobby.json: full contests leave the lobby
    before lock, and an entries file may still hold them."""
    data = data or lobby()
    G = draft_groups(data)
    for day, rows in G.groupby(G.start.dt.strftime("%Y-%m-%d")):
        folder = Path(root) / day
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "dk_lobby.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        for r in rows.itertuples():
            now = contests(r.group, data).to_dict("records")
            before = old.get(str(r.group), {}).get("contests", [])
            ids = {c["contest_id"] for c in now}
            old[str(r.group)] = {"game_type": r.game_type, "game_type_id": int(r.game_type_id), "games": int(r.games),
                                 "start": str(r.start), "label": r.label,
                                 "contests": now + [c for c in before if c["contest_id"] not in ids]}
        path.write_text(json.dumps(old))


def saved_lobby(root: Path) -> pd.DataFrame:
    """Contests (with their group) kept by `save_lobby` under `root`, every date; empty frame if none."""
    rows = []
    for path in sorted(Path(root).glob("*/dk_lobby.json")):
        try:
            d = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        rows += [{"group": int(k), **c} for k, v in d.items() for c in v["contests"]]
    cols = ["group", "contest_id", "name", "entry_fee", "size", "entered", "max_per_user", "prizes"]
    return pd.DataFrame(rows, columns=cols).drop_duplicates("contest_id", keep="last")


def salaries(group: int, game_type_id: int = SHOWDOWN) -> pd.DataFrame:
    """The salary file as DraftKings serves it: Position, Name + ID, Name, ID, Roster Position, Salary, Game Info,
    TeamAbbrev, AvgPointsPerGame, Status."""
    text = _get("/lineup/getavailableplayerscsv", contestTypeId=game_type_id, draftGroupId=group).text
    return pd.read_csv(io.StringIO(text.lstrip("﻿")))


def payouts(contest_id: int) -> pd.DataFrame:
    """min_place, max_place, cash. Ticket or non-cash prizes count as 0."""
    html = _get("/contest/detailspop", contestId=contest_id, showDraftButton="false").text
    start = html.find("prize-payouts")
    rows = re.findall(r"<td>\s*(\d+)(?:st|nd|rd|th)(?:\s*-\s*(\d+)(?:st|nd|rd|th))?\s*</td>\s*<td>\s*([^<]*)</td>",
                      html[start:])
    out = []
    for lo, hi, prize in rows:
        cash = re.search(r"\$([\d,]+(?:\.\d+)?)", prize)
        out.append({"min_place": int(lo), "max_place": int(hi or lo),
                    "cash": float(cash.group(1).replace(",", "")) if cash else 0.0})
    return pd.DataFrame(out, columns=["min_place", "max_place", "cash"])


def read_entries(file) -> pd.DataFrame:
    """A DKEntries.csv: one row per entry (Entry ID, Contest Name, Contest ID, Entry Fee, then the roster slots).
    DraftKings appends the instructions and the salary list to the right of the entries, so later rows are wider
    than the header; everything past the roster slots is dropped."""
    if hasattr(file, "getvalue"):            # Streamlit's UploadedFile / BytesIO: whole buffer on every rerun
        raw = file.getvalue()
    elif hasattr(file, "read"):
        raw = file.read()
    else:
        with open(file, "rb") as f:
            raw = f.read()
    text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
    rows = list(csv.reader(io.StringIO(text)))
    head = rows[0]
    stop = next((i for i, c in enumerate(head) if c.strip() in ("", "Instructions")), len(head))
    head = head[:stop]
    body = [(r + [""] * stop)[:stop] for r in rows[1:] if r and r[0].strip().isdigit()]
    return pd.DataFrame(body, columns=head, dtype=str)


def not_entries(file) -> str | None:
    """Why this isn't a DKEntries.csv with entries in it (None if it is one)."""
    try:
        e = read_entries(file)
    except (IndexError, ValueError, csv.Error):      # ValueError: not text
        return "it isn't a CSV text file"
    missing = [c for c in ("Entry ID", "Contest ID") if c not in e.columns]
    if missing:
        shown = ", ".join(c for c in e.columns[:3] if c) or "nothing"
        return f"its columns don't include {' or '.join(missing)} (they start with {shown})"
    return None if len(e) else "it has no entries in it"


def fill_entries(entries: pd.DataFrame, lineups: dict[str, list[list[int]]], names: dict[int, str]) -> pd.DataFrame:
    """Entries with each contest's lineups written into its rows, slot by slot, as "Name (ID)"; `lineups` maps a
    Contest ID to lists of DraftKings player ids in roster-slot order (captain first)."""
    out = entries.copy()
    for cid, rows in out.groupby("Contest ID").indices.items():
        picks = lineups.get(str(cid), [])
        for row, lineup in zip(sorted(rows), picks):
            for i, pid in enumerate(lineup):              # by position: Showdown files have five columns named FLEX
                out.iat[row, 4 + i] = f"{names.get(pid, pid)} ({pid})"
    return out


def by_hand(filled: pd.DataFrame, players: dict[int, tuple[str, int]]) -> list[tuple[str, str]]:
    """Each filled entry as (heading, lineup text), to type into the DraftKings app. `players` maps a DraftKings id
    to (team, salary)."""
    slots = list(filled.columns[4:])
    cell = re.compile(r"(.+?)\s*\((\d+)\)")
    out = []
    for k in range(len(filled)):
        row = filled.iloc[k]
        lines, total = [], 0
        for i, c in enumerate(slots):
            hit = cell.match(str(row.iloc[i + 4]))
            if not hit:
                continue
            name, pid = hit[1], int(hit[2])
            team, salary = players.get(pid, ("", 0))
            total += salary
            lines.append(f"{c}: {name}" + (f" ({team}) ${salary:,}" if team else ""))
        if lines:
            lines.append(f"total ${total:,}")
            out.append((f"{row.iloc[0]}, {row.iloc[1]}", "\n".join(lines)))
    return out
