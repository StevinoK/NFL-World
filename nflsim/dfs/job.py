"""Lineup builds as jobs (nflsim/jobs.py): read spec.pkl, work, leave result.pkl.

    python -m nflsim.dfs.job build {job folder}

The spec holds the slate itself, so a job works on exactly what the page showed when its button was pressed.
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path


def say(text) -> None:
    print(text, flush=True)


def build(spec: dict) -> dict:
    from nflsim.dfs.field_model import FieldModel
    from nflsim.dfs.showdown import FIELD_MODEL, optimize
    plan = optimize(spec["slate"], spec["contests"], FieldModel.load(FIELD_MODEL), n_cand=spec["n_cand"],
                    objective=spec["objective"], slates=spec.get("slates", 20),
                    salary_floor=spec.get("salary_floor", 48_000), generator=spec.get("generator", "mvc-boot"),
                    progress=say)
    return {"plan": plan, "slate": spec["slate"], "run_at": spec["run_at"]}


def main(argv) -> int:
    kind, folder = argv[0], Path(argv[1])
    with open(folder / "spec.pkl", "rb") as f:
        spec = pickle.load(f)
    try:
        out = {"build": build}[kind](spec)
    except ValueError as e:                                  # the ways a slate or entries file can be unusable
        say(f"error: {e}")
        return 1
    tmp = folder / "result.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, folder / "result.pkl")
    say("done")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
