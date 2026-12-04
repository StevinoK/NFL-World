"""Simulator runs that keep going after the dashboard page that started them goes away.

The Game Simulator page prepares the games (fast), then ``start_job`` saves them with the run settings in a
job folder and starts ``python -m nflsim.sim.background_run <job folder>`` as its own process. That process runs
``execute_ridge_games``, writes progress to ``status.json`` as it goes, and saves the run's output folder at the
end, so leaving the page, locking a phone or restarting the hub does not stop it. The page only reads the job
folder.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from nflsim.paths import ROOT

JOBS = ROOT / "outputs" / "sim_jobs"
REPO = ROOT.parent
RUNNING, DONE, FAILED, CANCELLED = "running", "done", "failed", "cancelled"
PROGRESS_SECONDS = 1.0


# ------------------------------------------------------------------ results


def format_result(frames) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Game rows, player rows and a per-game summary from ``execute_ridge_games`` output."""
    games = pd.concat([pair[0] for pair in frames.values()], ignore_index=True)
    players = pd.concat([pair[1] for pair in frames.values()], ignore_index=True)
    games = games.assign(home_win=games.home_score.gt(games.away_score).astype(float))
    summary = games.groupby(["game_id", "week", "home_team", "away_team"], as_index=False).agg(
        simulations=("simulation", "count"), home_median=("home_score", "median"),
        away_median=("away_score", "median"), spread_median=("spread", "median"),
        total_median=("total", "median"), home_win_probability=("home_win", "mean"),
    )
    return games, players, summary


def output_run_directory(save_folder: str | Path, run_id: str, create: bool = True) -> Path:
    """The run's output folder, ``save_folder/run_id``; refuses path-like run IDs and existing folders."""
    name = str(run_id).strip()
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Run ID must be a single folder name without path separators")
    destination = Path(save_folder).expanduser().resolve() / name
    if destination.exists():
        raise FileExistsError(f"Output folder already exists: {destination}")
    if create:
        destination.mkdir(parents=True, exist_ok=False)
    return destination


def save_results(result, destination: Path, manifest: Dict[str, Any], mode: str) -> None:
    from nflsim.engine.fantasy import fantasy_correlation_matrix

    games, players, summary = format_result(result)
    games.to_csv(destination / "games.csv", index=False)
    players.to_csv(destination / "players.csv", index=False)
    summary.to_csv(destination / "summary.csv", index=False)
    if mode != "League ratings":
        fantasy_correlation_matrix(players).to_csv(destination / "fantasy_correlation.csv")
    manifest = {**manifest, "games": games.game_id.astype(str).unique().tolist()}
    (destination / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def load_results(destination: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    destination = Path(destination)
    return (pd.read_csv(destination / "games.csv"), pd.read_csv(destination / "players.csv"),
            pd.read_csv(destination / "summary.csv"))


# ------------------------------------------------------------------ job folder


def _write_json(path: Path, value: Dict[str, Any]) -> None:
    """Whole-file replace, so a reader never sees half a file."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        found = subprocess.run(["tasklist", "/FI", f"PID eq {int(pid)}", "/NH", "/FO", "CSV"],
                               capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return f'"{int(pid)}"' in found.stdout
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def start_job(games: Sequence[Any], *, artifact_dir: Path, bundle_hash: str, backend: str, parallelism: int,
              run_id: str, save_folder: str | Path, mode: str, manifest: Dict[str, Any],
              jobs_dir: Path = JOBS, launch: bool = True) -> Path:
    """Save the prepared games and settings in a new job folder and start its runner process."""
    destination = output_run_directory(save_folder, run_id, create=False)  # fail now, not after the run
    job = Path(jobs_dir) / str(run_id)
    if job.exists():
        raise FileExistsError(f"A simulator job named {run_id} already exists")
    job.mkdir(parents=True)
    with (job / "games.pkl").open("wb") as handle:
        pickle.dump(list(games), handle)
    _write_json(job / "job.json", {
        "run_id": str(run_id), "mode": mode, "backend": backend, "parallelism": int(parallelism),
        "artifact_dir": str(Path(artifact_dir).resolve()), "bundle_hash": bundle_hash,
        "destination": str(destination), "manifest": manifest,
        "games": [getattr(game, "game_id", "") for game in games],
        "simulations": int(sum(int(getattr(game, "simulations", 0)) for game in games)),
        "created": datetime.now().isoformat(timespec="seconds"),
    })
    _write_json(job / "status.json", {"state": RUNNING, "done": 0, "total": 0, "pid": None,
                                      "started": datetime.now().isoformat(timespec="seconds")})
    if launch:
        _launch(job)
    return job


def _launch(job: Path) -> None:
    flags = 0
    if os.name == "nt":
        # Own process group, no console window, and out of the hub's Windows job object where allowed, so ending
        # the hub (its scheduled restart kills only the hub's process) leaves the run going.
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    command = [sys.executable, "-m", "nflsim.sim.background_run", str(job)]
    log = (job / "log.txt").open("ab")
    try:
        try:
            process = subprocess.Popen(command, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, creationflags=flags | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0))
        except OSError:  # the job object forbids breakaway
            process = subprocess.Popen(command, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, creationflags=flags)
    finally:
        log.close()
    # A venv's python.exe is a launcher that starts the real interpreter as its child, so this pid is the launcher's.
    # The runner records its own pid in status.json; keep this one apart so neither write overwrites the other.
    (job / "launcher.pid").write_text(str(process.pid), encoding="utf-8")


def _pids(job: Path, current: Dict[str, Any]) -> List[int]:
    pids = [current.get("pid")]
    try:
        pids.append(int((job / "launcher.pid").read_text(encoding="utf-8").strip()))
    except (OSError, ValueError):
        pass
    return [int(pid) for pid in pids if pid]


def status(job: Path) -> Dict[str, Any]:
    """The job's status, with a runner that died without saying so reported as failed."""
    job = Path(job)
    current = _read_json(job / "status.json")
    pids = _pids(job, current)
    if current.get("state") == RUNNING and pids and not any(_alive(pid) for pid in pids):
        # Re-read: the runner may have finished between the two reads.
        current = _read_json(job / "status.json")
        if current.get("state") == RUNNING:
            current = {**current, "state": FAILED, "error": "The run stopped without finishing (process ended)."}
            _write_json(job / "status.json", current)
    return current


def job_info(job: Path) -> Dict[str, Any]:
    return _read_json(Path(job) / "job.json")


def recent_jobs(limit: int = 10, jobs_dir: Path = JOBS) -> List[Path]:
    """Newest first."""
    jobs_dir = Path(jobs_dir)
    if not jobs_dir.exists():
        return []
    folders = [path for path in jobs_dir.iterdir() if (path / "job.json").exists()]
    return sorted(folders, key=lambda path: path.stat().st_mtime, reverse=True)[:limit]


def cancel(job: Path) -> None:
    """Stop the runner and its simulation workers."""
    job = Path(job)
    current = _read_json(job / "status.json")
    if current.get("state") != RUNNING:
        return
    for pid in _pids(job, current):
        if not _alive(pid):
            continue
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            os.kill(pid, 9)
    _write_json(job / "status.json", {**current, "state": CANCELLED,
                                      "finished": datetime.now().isoformat(timespec="seconds")})


# ------------------------------------------------------------------ runner process


def run(job: Path) -> None:
    from nflsim.sim.execution import execute_ridge_games

    job = Path(job)
    settings = job_info(job)
    current = {**_read_json(job / "status.json"), "state": RUNNING, "pid": os.getpid()}
    _write_json(job / "status.json", current)
    last = [0.0]

    def progress(done: int, total: int) -> None:
        now = time.monotonic()
        if now - last[0] >= PROGRESS_SECONDS or done >= total:
            last[0] = now
            current.update(done=int(done), total=int(total))
            _write_json(job / "status.json", current)

    try:
        with (job / "games.pkl").open("rb") as handle:
            games = pickle.load(handle)
        result = execute_ridge_games(games, Path(settings["artifact_dir"]), settings["bundle_hash"],
                                     backend=settings["backend"], parallelism=int(settings["parallelism"]),
                                     run_id=settings["run_id"], progress=progress)
        destination = Path(settings["destination"])
        destination.mkdir(parents=True, exist_ok=False)
        save_results(result, destination, settings["manifest"], settings["mode"])
        current.update(state=DONE, destination=str(destination), finished=datetime.now().isoformat(timespec="seconds"))
    except BaseException as error:  # record every way out, including a Ctrl+C
        current.update(state=FAILED, error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(),
                       finished=datetime.now().isoformat(timespec="seconds"))
        _write_json(job / "status.json", current)
        raise
    _write_json(job / "status.json", current)
    (job / "games.pkl").unlink(missing_ok=True)  # the output folder has everything worth keeping


if __name__ == "__main__":
    run(Path(sys.argv[1]))
