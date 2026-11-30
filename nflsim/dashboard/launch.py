"""Open a dashboard in the browser, starting its Streamlit server first if it isn't already running.

The desktop shortcuts call this with pythonw, so there is no console window; each server keeps running in the
background after its browser tab closes, and clicking the shortcut again reuses it. Server output goes to
nflsim/outputs/dashboard_logs.

A running server keeps the code it started with. The hub notes the commit it started on
(nflsim/outputs/dashboard_logs/hub.json); when a newer one is committed, `serve` restarts it while no page is
running (NFL pages do their work while their script runs, and each run leaves a marker in hub_runs/ until it
ends), and every hub page shows a restart button. Open but idle pages just reconnect after a restart.

    pythonw nflsim/dashboard/launch.py hub        # open the hub in the browser
    pythonw nflsim/dashboard/launch.py serve      # only the hub server, no browser (the "NFL Hub" scheduled task)
    pythonw nflsim/dashboard/launch.py restart    # the hub again, on the code as it is now
"""

from __future__ import annotations

import ctypes
import json
import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# Name: (script, port); ports match .claude/launch.json.
DASHBOARDS = {
    "hub": ("nflsim/dashboard/hub.py", 8516),
    "simulator": ("nflsim/dashboard/app.py", 8517),
    "dfs": ("nflsim/dfs/dashboard.py", 8518),
    "ridge": ("nflsim/ridge/explorer.py", 8519),
    "players": ("player_value/explorer.py", 8520),
}
STARTUP_SECONDS = 180
LOGS = REPO / "nflsim/outputs/dashboard_logs"
STATE = LOGS / "hub.json"
RUNS = LOGS / "hub_runs"
STALE_RUN_HOURS = 12  # a marker this old is left over from a killed server, not a live run


def listening(port: int) -> bool:
    with socket.socket() as connection:
        connection.settimeout(0.5)
        return connection.connect_ex(("127.0.0.1", port)) == 0


def ensure_running(name: str) -> str:
    script, port = DASHBOARDS[name]
    if not listening(port):
        LOGS.mkdir(parents=True, exist_ok=True)
        log_path = LOGS / f"{name}.log"
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])),
                       "PYTHONIOENCODING": "utf-8"}
        python = Path(sys.executable).with_name("python.exe")
        if name == "hub":
            STATE.write_text(json.dumps({"commit": commit()}))
        with open(log_path, "w", encoding="utf-8") as log:
            server = subprocess.Popen(
                [str(python), "-m", "streamlit", "run", str(REPO / script), "--server.port", str(port), "--server.address", "localhost",
                 "--server.headless", "true", "--server.fileWatcherType", "none"],
                cwd=REPO, env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        deadline = time.monotonic() + STARTUP_SECONDS
        while not listening(port):
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"The {name} dashboard did not start. See {log_path}")
            time.sleep(0.5)
    return f"http://localhost:{port}"


def commit() -> str:
    """The checked-out commit, read from .git (no git program needed)."""
    try:
        head = (REPO / ".git" / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head
        ref = REPO / ".git" / head[5:]
        if ref.exists():
            return ref.read_text().strip()
        packed = (REPO / ".git" / "packed-refs").read_text().splitlines()
        return next((x.split()[0] for x in packed if x.endswith(" " + head[5:])), "")
    except OSError:
        return ""


def outdated() -> bool:
    """Has something been committed since the running hub started?"""
    try:
        was = json.loads(STATE.read_text())["commit"]
    except (OSError, ValueError, KeyError):
        return False
    now = commit()
    return bool(was and now and was != now)


def run_started(session_id: str) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    marker = RUNS / f"{session_id}.run"
    marker.write_text(str(time.time()))
    return marker


def run_finished(marker: Path) -> None:
    try:
        marker.unlink()
    except OSError:
        pass


def busy() -> bool:
    """Is any hub page in the middle of a run?"""
    cutoff = time.time() - STALE_RUN_HOURS * 3600
    try:
        return any(m.stat().st_mtime > cutoff for m in RUNS.glob("*.run"))
    except OSError:
        return False


def connections(port: int) -> "tuple[int | None, int]":
    """(process id listening on the port, number of open connections to it)."""
    out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True,
                         creationflags=subprocess.CREATE_NO_WINDOW).stdout
    rows = [x.split() for x in out.splitlines()]
    rows = [x for x in rows if len(x) == 5 and x[1].endswith(f":{port}")]
    pid = next((int(x[4]) for x in rows if x[3] == "LISTENING"), None)
    return pid, sum(x[3] == "ESTABLISHED" for x in rows)


def restart(name: str = "hub") -> None:
    port = DASHBOARDS[name][1]
    pid, _ = connections(port)
    if pid:
        for marker in RUNS.glob("*.run"):  # the killed server's runs end with it
            run_finished(marker)
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        deadline = time.monotonic() + 20
        while listening(port) and time.monotonic() < deadline:
            time.sleep(0.2)
    ensure_running(name)


def restart_later() -> None:
    """Restart the hub from a process of its own (the caller is the hub)."""
    subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")), str(Path(__file__).resolve()), "restart"], cwd=REPO,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)


def main():
    if sys.argv[1:] == ["serve"]:
        port = DASHBOARDS["hub"][1]
        # Only while no page is mid-run: NFL pages run their work in the page.
        if listening(port) and outdated() and not busy():
            restart()
        ensure_running("hub")
        return
    if sys.argv[1:] == ["restart"]:
        restart()
        return
    try:
        webbrowser.open(ensure_running(sys.argv[1]))
    except (IndexError, KeyError, OSError, RuntimeError) as error:
        ctypes.windll.user32.MessageBoxW(None, str(error), "NFL dashboard", 0x10)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
