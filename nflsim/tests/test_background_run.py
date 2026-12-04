from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd
import pytest

from nflsim.sim import background_run as bg
from nflsim.sim import execution


@dataclass(frozen=True)
class Game:
    game_id: str
    week: int
    simulations: int


def fake_results(games, *args, progress=None, **kwargs):
    out = {}
    total = sum(game.simulations for game in games)
    done = 0
    for game in games:
        rows = pd.DataFrame({"game_id": game.game_id, "week": game.week, "home_team": "HOM", "away_team": "AWY",
                             "simulation": range(1, game.simulations + 1), "home_score": [24, 17][:game.simulations],
                             "away_score": [20, 21][:game.simulations]})
        rows["spread"], rows["total"] = rows.home_score - rows.away_score, rows.home_score + rows.away_score
        players = pd.DataFrame({"game_id": game.game_id, "week": game.week, "simulation": 1, "team": "HOM",
                                "position": "QB", "player_name": "Q", "fantasy_points": 20.0}, index=[0])
        done += game.simulations
        if progress:
            progress(done, total)
        out[game.game_id] = (rows, players)
    return out


def start(tmp_path, run_id="run-1"):
    return bg.start_job([Game("G1", 1, 2)], artifact_dir=tmp_path, bundle_hash="abc", backend="Local", parallelism=1,
                        run_id=run_id, save_folder=tmp_path / "out", mode="League ratings",
                        manifest={"run_id": run_id}, jobs_dir=tmp_path / "jobs", launch=False)


def test_a_job_runs_to_saved_results(tmp_path, monkeypatch):
    monkeypatch.setattr(execution, "execute_ridge_games", fake_results)
    job = start(tmp_path)
    assert bg.job_info(job)["simulations"] == 2
    bg.run(job)
    state = bg.status(job)
    assert state["state"] == bg.DONE and state["done"] == state["total"] == 2
    games, players, summary = bg.load_results(state["destination"])
    assert len(games) == 2 and summary.loc[0, "home_win_probability"] == 0.5
    manifest = json.loads((tmp_path / "out" / "run-1" / "run_manifest.json").read_text())
    assert manifest["games"] == ["G1"]
    assert not (job / "games.pkl").exists()
    assert bg.recent_jobs(jobs_dir=tmp_path / "jobs") == [job]


def test_a_failed_run_says_why(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise ValueError("bundle mismatch")

    monkeypatch.setattr(execution, "execute_ridge_games", boom)
    job = start(tmp_path)
    with pytest.raises(ValueError):
        bg.run(job)
    state = bg.status(job)
    assert state["state"] == bg.FAILED and "bundle mismatch" in state["error"]
    assert not (tmp_path / "out" / "run-1").exists()


def test_a_runner_that_died_reads_as_failed(tmp_path, monkeypatch):
    job = start(tmp_path)
    bg._write_json(job / "status.json", {**bg.status(job), "pid": 99999999})
    monkeypatch.setattr(bg, "_alive", lambda pid: False)
    assert bg.status(job)["state"] == bg.FAILED
    bg.cancel(job)  # not running any more: nothing to stop, state unchanged
    assert bg.status(job)["state"] == bg.FAILED


def test_a_live_launcher_keeps_the_job_running(tmp_path, monkeypatch):
    job = start(tmp_path)
    bg._write_json(job / "status.json", {**bg.status(job), "pid": 111})
    (job / "launcher.pid").write_text("222")
    monkeypatch.setattr(bg, "_alive", lambda pid: pid == 222)  # runner pid not visible yet, launcher alive
    assert bg.status(job)["state"] == bg.RUNNING
    monkeypatch.setattr(bg, "_alive", lambda pid: False)
    assert bg.status(job)["state"] == bg.FAILED


def test_existing_output_folders_and_job_names_are_refused_up_front(tmp_path):
    (tmp_path / "out" / "taken").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        start(tmp_path, "taken")
    start(tmp_path, "run-2")
    with pytest.raises(FileExistsError):
        start(tmp_path, "run-2")
    with pytest.raises(ValueError):
        start(tmp_path, "../outside")
