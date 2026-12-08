"""What lets a page be left and picked up again, on the same device or another: job panels and kept uploads.

Ported from the NBA repo (nbasim/dashboard/remote.py)."""

from __future__ import annotations

import io
import time

import pandas as pd
import streamlit as st

from nflsim import jobs
from nflsim.dfs import draftkings as dk
from nflsim.paths import ROOT

UPLOADS = ROOT / "outputs" / "dashboard_uploads"
# What Android itself calls a .csv, and what Chrome there asks the file picker for on a page that wants ".csv" (DraftKings').
# Served as text/csv, the downloaded file keeps that label and the picker greys it out.
CSV = "text/comma-separated-values"
SHOWN_FOR = 30 * 60        # seconds a finished job stays on the page
WORDS = {"starting": "starting", "waiting": "waiting for another run", "running": "running", "done": "done", "failed": "failed",
         "stopped": "stopped", "died": "ended early (restart or crash)"}


def _eastern(t: float) -> pd.Timestamp:
    return pd.Timestamp(t, unit="s", tz="UTC").tz_convert("America/New_York")


def clock(t: float) -> str:
    return f"{_eastern(t):%I:%M %p} ET".lstrip("0")


def _span(s: float) -> str:
    s = int(s)
    return f"{s // 3600} h {s % 3600 // 60} min" if s >= 3600 else f"{s // 60} min {s % 60:02d} s" if s >= 60 else f"{s} s"


def _draw(kinds: tuple, key: str) -> None:
    now = {}
    for kind in kinds:
        new = jobs.recent(kind)[:1]
        if not new or not (new[0].active or time.time() - (new[0].ended or new[0].started) < SHOWN_FOR):
            continue
        j = now[kind] = new[0]
        icon = {"done": "✅", "failed": "⚠️", "died": "⚠️", "stopped": "⏹️"}.get(j.status, "⏳")
        with st.expander(f"{icon} {j.label}: {WORDS[j.status]} ({_span(j.seconds)}, started {clock(j.started)})",
                         expanded=j.active or j.status in ("failed", "died")):
            st.code(j.tail() or "no output yet")
            if j.active and st.button("Stop", key=f"stop_{j.id}"):
                j.stop()
                st.rerun()
    seen, state = st.session_state.get(key), {k: (j.id, j.active) for k, j in now.items()}
    st.session_state[key] = state
    if seen is not None and seen != state:          # started or ended, here or on another device: the page changes
        st.rerun()


def panel(*kinds: str) -> None:
    """The newest job of each kind, following it while it runs."""
    key = "jobs_" + "_".join(kinds)
    st.fragment(_draw, run_every=3 if any(jobs.running(k) for k in kinds) else 20)(kinds, key)


def kept(file, name: str):
    """The uploaded file; with none in this session, today's last one from any session. Returns (file, when or None)."""
    path = UPLOADS / f"{name}.csv"
    if file is not None:
        mark = f"kept_{name}"
        if st.session_state.get(mark) != file.file_id:      # once: an old tab must not write over a newer upload
            UPLOADS.mkdir(parents=True, exist_ok=True)
            path.write_bytes(file.getvalue())
            st.session_state[mark] = file.file_id
            print(f"upload {name}: {getattr(file, 'name', '')} ({getattr(file, 'type', '')})", flush=True)    # the device's label
        return file, None
    if path.exists() and _eastern(path.stat().st_mtime).date() == pd.Timestamp.now(tz="America/New_York").date():
        return io.BytesIO(path.read_bytes()), path.stat().st_mtime
    return None, None


def entries_file(label: str, name: str, help: str | None = None, key: str | None = None):
    """An uploader for a DKEntries.csv, kept for the day if it is one. Returns (file, when or None) as `kept` does.

    It takes any file and looks inside: with type="csv" a phone can pick other CSVs but not DKEntries.csv (Android
    filters on its own label for a file, not on the name)."""
    up = st.file_uploader(label, help=help, key=key)
    why = dk.not_entries(up) if up is not None else None
    if why:
        st.error(f"{up.name} isn't a DraftKings entries file: {why}. Remove it and choose DKEntries.csv.")
    file, when = kept(None if why else up, name)
    if when and dk.not_entries(file):
        return None, None
    return file, when


def by_hand(filled: pd.DataFrame, players: dict[int, tuple[str, int]]) -> None:
    """The lineups as text, for a phone that can't give DraftKings the file. `players`: DraftKings id -> (team, salary)."""
    texts = dk.by_hand(filled, players)
    with st.expander(f"Type them into the DraftKings app instead ({len(texts)})"):
        st.caption("The same lineups as in the file.")
        for head, text in texts:
            st.caption(head)
            st.code(text, language=None)


def forget(name: str) -> None:
    (UPLOADS / f"{name}.csv").unlink(missing_ok=True)
