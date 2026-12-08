"""One app for every dashboard, with tabs across the top.

    streamlit run nflsim/dashboard/hub.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from nflsim.dashboard import launch

DASHBOARD = REPO / "nflsim/dashboard"
PAGES = {
    "Simulate": [
        st.Page(DASHBOARD / "app.py", title="Game Simulator", url_path="simulator"),
        st.Page(DASHBOARD / "season_experiments.py", title="Season QB Experiments", url_path="season"),
    ],
    "Results": [
        st.Page(DASHBOARD / "weekly_results.py", title="Weekly Matchups", url_path="matchups", default=True),
        st.Page(DASHBOARD / "synthetic_results.py", title="League Ratings", url_path="synthetic"),
        st.Page(DASHBOARD / "game_report_page.py", title="Game Report", url_path="game-report"),
    ],
    "Tools": [
        st.Page(REPO / "nflsim/dfs/page.py", title="DFS Optimizer", url_path="dfs"),
        st.Page(REPO / "nflsim/dfs/dashboard.py", title="DFS from CSV files", url_path="dfs-files"),
        st.Page(REPO / "nflsim/ridge/explorer.py", title="Ridge Graph Builder", url_path="ridge"),
        st.Page(REPO / "player_value/explorer.py", title="Player Estimates", url_path="players"),
    ],
}

page = st.navigation(PAGES, position="top")
if launch.outdated():
    c = st.columns([4, 1], vertical_alignment="center")
    c[0].info("A newer version of the code is ready. Restarting the hub takes a few seconds and stops anything "
              "still running on an open page.")
    if c[1].button("Restart the hub", use_container_width=True):
        launch.restart_later()
        st.toast("Restarting...")
# Mark this run so the scheduled restart waits for it (launch.busy()).
context = get_script_run_ctx()
marker = launch.run_started(context.session_id if context else "unknown")
try:
    page.run()
finally:
    launch.run_finished(marker)
