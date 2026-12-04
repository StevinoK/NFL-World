"""The Modal image ships a hand-kept file list; a worker import missing from it only fails on Modal."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from nflsim.paths import ROOT
from nflsim.remote.modal_app import WORKER_FILES


def _module_file(module: str) -> Path | None:
    path = ROOT.joinpath(*module.split(".")[1:])
    if (path / "__init__.py").exists():
        return path / "__init__.py"
    if path.with_suffix(".py").exists():
        return path.with_suffix(".py")
    return None


def worker_closure() -> set[str]:
    """Every nflsim file reachable from the worker by import, including imports inside functions."""
    seen: set[Path] = set()
    todo = [ROOT / "remote" / "worker.py", ROOT / "remote" / "modal_app.py"]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        todo += [ROOT / parent / "__init__.py" for parent in path.relative_to(ROOT).parents
                 if (ROOT / parent / "__init__.py").exists()]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules = [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
            else:
                continue
            todo += [found for module in modules if module.startswith("nflsim") and (found := _module_file(module))]
    return {path.relative_to(ROOT).as_posix() for path in seen}


def test_the_modal_image_ships_every_file_the_worker_imports():
    missing = sorted(worker_closure() - set(WORKER_FILES))
    assert not missing, f"add to WORKER_FILES in nflsim/remote/modal_app.py: {missing}"


MODAL_PACKAGES = {"numpy", "pandas", "sklearn", "scipy", "joblib", "greenlet", "nfl_data_py", "torch", "modal", "nflsim"}


def _is_stdlib(name: str) -> bool:
    import importlib.util
    import sysconfig

    if name in sys.builtin_module_names:
        return True
    spec = importlib.util.find_spec(name)
    origin = str(getattr(spec, "origin", "") or "")
    stdlib = Path(sysconfig.get_paths()["stdlib"]).resolve()
    return spec is not None and origin not in {"", "None"} and "site-packages" not in origin and \
        (origin in {"built-in", "frozen"} or stdlib in Path(origin).resolve().parents)


def test_module_level_imports_are_installed_on_modal():
    """requirements-modal.txt plus torch; anything else must be imported inside the function that needs it."""
    outside = set()
    for name in worker_closure():
        if not name.endswith(".py"):
            continue
        for node in ast.parse((ROOT / name).read_text(encoding="utf-8")).body:
            modules = [alias.name for alias in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else []
            outside |= {f"{module.split('.')[0]} ({name})" for module in modules
                        if module.split(".")[0] not in MODAL_PACKAGES | {"__future__"} and not _is_stdlib(module.split(".")[0])}
    assert not outside, f"not installed in the Modal image: {sorted(outside)}"


def test_every_listed_file_exists():
    assert [name for name in WORKER_FILES if not (ROOT / name).exists()] == []
