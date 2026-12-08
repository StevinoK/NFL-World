"""Long runs started from a page (DFS lineup builds) as processes of their own.

A page that runs something inside its browser session loses it when the session ends, which on a phone is whenever the
screen locks. A job here belongs to nobody: `start` writes a folder in nflsim/outputs/jobs and launches a detached
runner, which runs the command, keeps its output in log.txt and its status in state.json. Any page on any device can show
it, stop it or load what it left (`result.pkl`).

A runner holds a lock on its folder's `alive` file for as long as it lives, so a job whose lock is free and that never
wrote an end has died (reboot, crash). Jobs of one lane (`LANES`) take turns. Ported from the NBA repo (nbasim/jobs.py);
Game Simulator runs have their own runner (nflsim/sim/background_run.py). Only the standard library is imported here.
"""

from __future__ import annotations

import contextlib
import json
import msvcrt
import os
import pickle
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from nflsim.paths import REPO, ROOT

JOBS = Path(os.environ.get("NFLSIM_JOBS") or ROOT / "outputs" / "jobs")      # the variable is for trying things out
LANES = {"build": "build"}
ACTIVE = ("starting", "waiting", "running")
STARTUP = 30.0             # seconds a new job may take to take its lock
KEEP = 40                  # finished job folders kept
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


# -- file locks ------------------------------------------------------------------------------------------------------

def _lock(path: Path):
    """The open, locked file, or None when someone else holds it."""
    f = open(path, "a+b")
    try:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        return f
    except OSError:
        f.close()
        return None


def _unlock(f) -> None:
    f.seek(0)
    with contextlib.suppress(OSError):
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    f.close()


def _held(path: Path) -> bool:
    if not path.exists():
        return False
    f = _lock(path)
    if f is None:
        return True
    _unlock(f)
    return False


@contextlib.contextmanager
def lane(name: str | None, waiting=lambda: None, every: float = 2.0):
    """Hold a lane's lock, waiting for whoever has it."""
    if not name:
        yield
        return
    JOBS.mkdir(parents=True, exist_ok=True)
    told = False
    while (f := _lock(JOBS / f"{name}.lane")) is None:
        if not told:
            waiting()
            told = True
        time.sleep(every)
    try:
        yield
    finally:
        _unlock(f)


# -- a job -----------------------------------------------------------------------------------------------------------

@dataclass
class Job:
    folder: Path

    def _json(self, name: str) -> dict:
        for _ in range(5):                                   # a reader can land on the moment it is replaced
            try:
                return json.loads((self.folder / name).read_text(encoding="utf-8"))
            except FileNotFoundError:
                return {}
            except (OSError, ValueError):
                time.sleep(0.02)
        return {}

    def __post_init__(self):
        self.info = self._json("job.json")
        s = self._json("state.json")
        status = s.get("status", "starting")
        if status in ACTIVE:
            alive = _held(self.folder / "alive")
            if not alive:
                s = self._json("state.json")                 # it may have ended between the two looks
                status = s.get("status", "starting")
            if status in ("waiting", "running") and not alive or (
                    status == "starting" and not alive and time.time() - self.started > STARTUP):
                status = "died"
        self.state, self.status = s, status

    id = property(lambda self: self.folder.name)
    kind = property(lambda self: self.info.get("kind", ""))
    label = property(lambda self: self.info.get("label", self.kind))
    meta = property(lambda self: self.info.get("meta", {}))
    started = property(lambda self: float(self.info.get("started", 0.0)))
    ended = property(lambda self: self.state.get("ended"))
    active = property(lambda self: self.status in ACTIVE)
    ok = property(lambda self: self.status == "done")
    result_path = property(lambda self: self.folder / "result.pkl")

    @property
    def seconds(self) -> float:
        return (self.ended or time.time()) - self.started

    def tail(self, lines: int = 12) -> str:
        try:
            text = (self.folder / "log.txt").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        keep = [x.rstrip() for x in text.splitlines() if x.strip() and "Warning" not in x and " hl=" not in x]
        return "\n".join(keep[-lines:])

    def spec(self):
        with open(self.folder / "spec.pkl", "rb") as f:
            return pickle.load(f)

    def result(self):
        with open(self.result_path, "rb") as f:
            return pickle.load(f)

    def stop(self) -> None:
        pid = self.state.get("pid")
        if pid and _held(self.folder / "alive"):             # the lock says the pid is still this job's
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, creationflags=NO_WINDOW)
            _write(self.folder / "state.json", {**self.state, "status": "stopped", "ended": time.time()})


def _write(path: Path, data: dict) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    for _ in range(50):                                      # Windows refuses to replace a file someone is reading
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.02)
    os.replace(tmp, path)


def recent(*kinds: str) -> list[Job]:
    """Jobs of these kinds (all when none are named), newest first."""
    if not JOBS.exists():
        return []
    out = [Job(p) for p in sorted(JOBS.iterdir(), reverse=True) if (p / "job.json").is_file()
           and (not kinds or p.name.rsplit("_", 1)[-1] in kinds)]
    return out


def running(kind: str) -> Job | None:
    return next((j for j in recent(kind) if j.active), None)


def start(kind: str, label: str, args: list[str], meta: dict | None = None, spec=None) -> Job:
    """Run `python -m *args` as a job ("{job}" in args is its folder). A kind has one job at a time: while one is
    active it is returned instead. `spec` is pickled to spec.pkl for the job to read."""
    now = running(kind)
    if now is not None:
        return now
    folder = JOBS / f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000_000:09d}_{kind}"
    folder.mkdir(parents=True)
    if spec is not None:
        with open(folder / "spec.pkl", "wb") as f:
            pickle.dump(spec, f, protocol=pickle.HIGHEST_PROTOCOL)
    _write(folder / "job.json", {"kind": kind, "label": label, "meta": meta or {}, "started": time.time(),
                                 "args": [a.replace("{job}", str(folder)) for a in args]})
    with open(folder / "runner.txt", "w") as out:            # only what the runner itself says if it can't start
        subprocess.Popen([sys.executable, "-m", "nflsim.jobs", str(folder)], cwd=REPO, stdin=subprocess.DEVNULL, stdout=out,
                         stderr=subprocess.STDOUT, creationflags=NO_WINDOW | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    prune()
    return Job(folder)


def prune(keep: int = KEEP) -> None:
    for j in [j for j in recent() if not j.active][keep:]:
        shutil.rmtree(j.folder, ignore_errors=True)


def run(folder: Path) -> int:
    """The runner: take the lock, wait for the lane, run the command."""
    for _ in range(50):                                      # a page looking at the lock holds it for a moment
        alive = _lock(folder / "alive")
        if alive is not None:
            break
        time.sleep(0.1)
    else:
        return 1
    info = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    state = {"pid": os.getpid(), "status": "waiting"}
    say = lambda **kw: _write(folder / "state.json", {**state, **kw})  # noqa: E731
    code = 1
    try:
        with open(folder / "log.txt", "a", encoding="utf-8") as log:
            def waiting():
                say(status="waiting")
                log.write("waiting for another run to finish\n")
                log.flush()
            with lane(LANES.get(info["kind"]), waiting):
                say(status="running")
                code = subprocess.call([sys.executable, "-u", "-W", "ignore", "-m", *info["args"]], cwd=REPO, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW,
                                       env={**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "8"})
    finally:
        say(status="done" if code == 0 else "failed", code=code, ended=time.time())
        _unlock(alive)
    return code


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1])))
