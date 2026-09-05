"""Run-directory bookkeeping, seeding, and small JSON/IO helpers.

Every stage writes into ``runs/<timestamp>_<stage>/`` so nothing is silently
overwritten and the exact config + command + git state are recorded for
reproducibility.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


# Layout: this file is <code root>/localcomp/runs.py
SRC_DIR = Path(__file__).resolve().parent      # <code root>/localcomp
CODE_ROOT = SRC_DIR.parent                     # <code root>
# ``runs/`` defaults to ``<code root>/runs``. Export ``DFM_RUNS_DIR`` to redirect
# run directories elsewhere, for instance onto a scratch filesystem.
RUNS_DIR = Path(os.environ.get("DFM_RUNS_DIR", CODE_ROOT / "runs"))


def add_dfm_to_path() -> None:
    """Make the ``dfm_text`` package importable.

    It is vendored at ``localcomp/dfm_text`` and so is already importable via the
    package; this remains only so that modules written against the flat layout
    (``import dfm_text.path``) keep working.
    """
    p = str(SRC_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def timestamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def git_status() -> str:
    try:
        out = subprocess.run(
            ["git", "status", "--short", "--branch"],
            cwd=str(CODE_ROOT), capture_output=True, text=True, timeout=20,
        )
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(CODE_ROOT), capture_output=True, text=True, timeout=20,
        )
        return f"HEAD {head.stdout.strip()}\n{out.stdout}"
    except Exception as exc:  # pragma: no cover - best effort only
        return f"git status unavailable: {exc}\n"


def make_run_dir(stage: str, tag: str | None = None) -> Path:
    """Create and return a fresh ``runs/<timestamp>_<stage>`` directory.

    Never reuses or overwrites an existing directory. If the timestamped name
    already exists (e.g. several conditions launched within the same second),
    a numeric suffix ``_001``, ``_002``, ... is appended until a free name is
    found. When there is no collision the base name is used unchanged, so
    existing behaviour and layout are preserved.
    """
    base = f"{timestamp()}_{stage}"
    if tag:
        base += f"_{tag}"
    run_dir = RUNS_DIR / base
    suffix = 0
    while True:
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir
        except FileExistsError:
            suffix += 1
            if suffix > 999:
                raise FileExistsError(
                    f"could not allocate a free run dir for base {base!r} "
                    f"after 999 attempts"
                )
            run_dir = RUNS_DIR / f"{base}_{suffix:03d}"


def record_run(run_dir: Path, config: dict, argv: list[str] | None = None) -> None:
    """Persist config.yaml, command.txt, git_status.txt into ``run_dir``."""
    import yaml

    with open(run_dir / "config.yaml", "w") as fh:
        yaml.safe_dump(to_jsonable(config), fh, sort_keys=False)
    cmd = " ".join(argv if argv is not None else sys.argv)
    with open(run_dir / "command.txt", "w") as fh:
        fh.write(cmd + "\n")
    with open(run_dir / "git_status.txt", "w") as fh:
        fh.write(git_status())


class JsonlLogger:
    """Append-only JSONL metrics logger."""

    def __init__(self, path: str | os.PathLike):
        self.path = str(path)
        # Truncate any prior file (run dirs are unique, so this is a no-op normally).
        open(self.path, "w").close()

    def log(self, record: dict) -> None:
        with open(self.path, "a") as fh:
            fh.write(json.dumps(to_jsonable(record)) + "\n")


def load_yaml(path: str | os.PathLike) -> dict:
    import yaml

    with open(path, "r") as fh:
        return yaml.safe_load(fh) or {}


def save_json(path: str | os.PathLike, obj: Any) -> None:
    with open(path, "w") as fh:
        json.dump(to_jsonable(obj), fh, indent=2, sort_keys=True)


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def pick_device(requested: str) -> str:
    import torch

    if requested == "cuda" and not torch.cuda.is_available():
        print("[run_utils] cuda requested but unavailable; falling back to cpu")
        return "cpu"
    return requested
