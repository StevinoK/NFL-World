"""NFL schedules (with results and closing lines) from nflverse's games.csv.

Stands in for ``nfl_data_py.import_schedules``, which reads a copy at habitatring.com that went away
(404 since 2026-12). This is the file nflreadpy's ``load_schedules`` reads; nflreadpy itself needs
Python 3.10+, and NFL.venv runs 3.9.
"""

from __future__ import annotations

import io
import time
from typing import Iterable

import pandas as pd

SOURCES = (
    "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv",
    "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv",
)
CACHE_SECONDS = 600  # one download serves every caller in a run; scores and lines update during game days
_cache: dict = {}


def all_games() -> pd.DataFrame:
    """Every game since 1999, downloaded at most once per CACHE_SECONDS."""
    if _cache and time.time() - _cache["at"] < CACHE_SECONDS:
        return _cache["frame"]
    import requests  # here, not at the top: the Modal worker imports this module but never downloads, and has no requests

    errors = []
    for url in SOURCES:
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            frame = pd.read_csv(io.BytesIO(response.content), low_memory=False)
        except (requests.RequestException, ValueError) as error:
            errors.append(f"{url}: {error}")
            continue
        _cache.update(frame=frame, at=time.time())
        return frame
    raise RuntimeError("Could not download the nflverse schedule: " + "; ".join(errors))


def import_weekly_rosters(years: Iterable[int], columns=None) -> pd.DataFrame:
    """``nfl_data_py.import_weekly_rosters`` with game dates from nflverse: the library's own version reads the
    dead habitatring.com schedule just to work out each player's age on game day."""
    import nfl_data_py as nfl

    rosters = getattr(nfl, "__import_rosters")("weekly", list(years), columns)
    games = all_games()
    common = ["season", "week", "gameday"]
    dates = pd.concat([games[common + ["home_team"]].rename(columns={"home_team": "team"}),
                       games[common + ["away_team"]].rename(columns={"away_team": "team"})])
    if {"season", "week", "team", "birth_date"} <= set(rosters.columns):
        played = pd.to_datetime(rosters.merge(dates, on=["season", "week", "team"], how="left").gameday)
        rosters["age"] = ((played - rosters.birth_date).dt.days / 365.25).round(3).to_numpy()
    return rosters


def import_schedules(years: Iterable[int]) -> pd.DataFrame:
    """Games for ``years``, with nfl_data_py's columns (games.csv is the same file)."""
    if not isinstance(years, (list, range, tuple)):
        raise ValueError("Input must be list or range.")
    years = [int(year) for year in years]
    if min(years) < 1999:
        raise ValueError("Data not available before 1999.")
    games = all_games()
    return games[games["season"].isin(years)].reset_index(drop=True).copy()
