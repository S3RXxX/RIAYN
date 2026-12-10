"""Config loading and per-run output folders."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def make_run_dir(name: str, config: dict | None = None) -> Path:
    """Create ``results/runs/<name>/<timestamp>/`` and store the config plus
    environment info (git commit, Python version) in it."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = PROJECT_ROOT / "results" / "runs" / name / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    if config is not None:
        with open(run_dir / "config.yaml", "w", encoding="utf-8") as fh:
            yaml.safe_dump(config, fh, sort_keys=False)
    env = {"python": platform.python_version(), "machine": platform.node(), "git_commit": _git_commit()}
    (run_dir / "env.json").write_text(json.dumps(env, indent=2))
    return run_dir


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None
