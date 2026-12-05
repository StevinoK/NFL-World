import os
from pathlib import Path

import modal

from nflsim.paths import APP_NAME, REPO, ROOT, VOLUME_NAME
from nflsim.remote.modal_compat import artifact_mount

# The worker files are added to the image explicitly; mounting the whole package would upload outputs and artifacts.
app = modal.App(APP_NAME, include_source=False)
artifact_volume = modal.Volume.from_name(VOLUME_NAME)
image = modal.Image.debian_slim(python_version="3.11").pip_install_from_requirements(str(REPO / "requirements-modal.txt"))
image = image.pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cpu")
# Import closure of nflsim.remote.worker, imports inside functions included; test_modal_worker_files checks it.
WORKER_FILES = (
    "__init__.py", "paths.py", "bundle.py", "configuration.py", "schedules.py", "semantics.py",
    "engine/__init__.py", "engine/artifact_check.py", "engine/batching.py", "engine/cascade_trainer.py", "engine/defaults.py",
    "engine/fast_inputs.py", "engine/game_effects.py", "engine/injected_inputs.py", "engine/rules.py",
    "engine/fantasy.py", "engine/full_roster.py", "engine/model_architecture.py", "engine/ngmm_model.py", "engine/simulation_runtime.py",
    "features/__init__.py", "features/bayesian_history.py", "features/builder.py", "features/goal_line.py",
    "features/player_value.py", "features/pregame_tables.py", "features/weather.py",
    "remote/__init__.py", "remote/modal_app.py", "remote/modal_compat.py", "remote/worker.py",
    "ridge/__init__.py", "ridge/metrics.py", "sim/__init__.py", "sim/runtime.py", "sim/strength_draws.py",
    # Settings the engine reads with no fallback: timeouts (bundles that take them as inputs), overtime and kneels.
    "config/timeouts.json", "config/clock_fixes.json",
    # Full rosters (engine/full_roster.py, on by default): pick networks and exit rates.
    "config/full_roster/target_pick.json", "config/full_roster/target_pick_model.pt",
    "config/full_roster/rusher_pick.json", "config/full_roster/rusher_pick_model.pt", "config/full_roster/exits.json",
)
for name in WORKER_FILES:
    image = image.add_local_file(str(ROOT / name), f"/root/nflsim/{name}")

# Loaded when a container starts, before it takes any input. Modal stops a cancelled input by raising inside it; if
# that lands in a first `import torch`, the container is left with half-loaded modules and fails every later chunk.
with image.imports():
    import torch  # noqa: F401
    from nflsim.remote import worker as _worker  # noqa: F401

CUT_SHORT_IMPORT = "partially initialized module"


@app.function(name="simulate_chunk", image=image, cpu=1.0, memory=4096, timeout=1800, retries=1, scaledown_window=300, volumes={"/artifacts": artifact_mount(artifact_volume)})
def simulate_chunk(task):
    try:
        from nflsim.remote.worker import simulate_chunk as worker
        return worker({**task, "data_dir": str(Path("/artifacts/bundles") / task["bundle_hash"] / "runtime")})
    except (AttributeError, ImportError, RuntimeError) as error:
        if CUT_SHORT_IMPORT in str(error) or "TORCH_LIBRARY" in str(error):
            # An import in this container was cut short. End the container so Modal retries the chunk on a fresh one.
            print(f"Container has a cut-short import ({error}); exiting so it is replaced", flush=True)
            os._exit(1)
        raise