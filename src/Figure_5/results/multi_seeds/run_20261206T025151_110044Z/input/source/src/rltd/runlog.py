"""runlog.py — Experiment snapshot and artifact-logging utilities.

Provides helpers for the iterative experiment workflow used by each
Figure notebook:
  * Auto-numbered experiment directories (exp1/, exp2/, ...).
  * Timestamped run sub-directories for each execution.
  * Serialisation of dataclass configs to JSON, numpy arrays to .npz,
    and matplotlib figures to PNG.
  * Notebook file copying for reproducible snapshots.
"""

from __future__ import annotations

import json
import re
import shutil
import hashlib
import platform
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


_EXP_RE = re.compile(r"^exp(\d+)$")


def next_exp_number(fig_dir: Path) -> int:
    """Return the next exp number by scanning existing expN/ directories."""

    max_n = 0
    for p in fig_dir.iterdir():
        if not p.is_dir():
            continue
        m = _EXP_RE.match(p.name)
        if m:
            max_n = max(max_n, int(m.group(1)))
    return max_n + 1


def make_run_dir(exp_dir: Path, *, run_id: Optional[str] = None) -> Path:
    """Create expN/run_<timestamp>[/] directory and return it."""

    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = exp_dir / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def snapshot_notebook(fig_dir: Path, notebook_basename: str, exp_n: int, *, overwrite_notebook: bool = False) -> Path:
    """Create expN/ and copy current notebook into it. Returns exp_dir."""

    exp_dir = fig_dir / f"exp{exp_n}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    src = fig_dir / notebook_basename
    if not src.exists():
        raise FileNotFoundError(f"Notebook not found: {src}. If renamed, update NOTEBOOK_BASENAME.")

    dst = exp_dir / notebook_basename
    if dst.exists() and not overwrite_notebook:
        raise FileExistsError(f"{dst} exists. Pass overwrite_notebook=True or use a new exp_n.")

    shutil.copy2(src, dst)
    return exp_dir


def _to_jsonable(obj: Any) -> Any:
    if obj is None:
        return None
    if is_dataclass(obj):
        # asdict() may still contain non-JSON-native values (e.g., numpy arrays).
        # Recursively convert the resulting structure.
        return _to_jsonable(asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def save_config_json(run_dir: Path, config: Any, *, filename: str = "config.json") -> Path:
    path = run_dir / filename
    payload = _to_jsonable(config)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def save_npz(run_dir: Path, arrays: Dict[str, Any], *, filename: str = "artifacts.npz") -> Path:
    path = run_dir / filename
    np.savez_compressed(path, **arrays)
    return path


def save_figure(run_dir: Path, fig, *, stem: str, fmt: str = "png", dpi: int = 200) -> Path:
    path = run_dir / f"{stem}.{fmt}"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def create_experiment_run(parent: Path, cfg: dict, seeds, figure: int) -> Path:
    """Create an isolated run with configuration and execution provenance."""
    run = make_run_dir(parent, run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    save_config_json(run, cfg)
    root = Path(__file__).resolve().parents[2]
    sources = (sorted((root / "src" / f"Figure_{figure}").glob("*.py"))
               + sorted((root / "src" / "rltd").glob("*.py")))
    if figure == 5:
        sources += [root / "src" / "Figure_4" / "experiment.py",
                    root / "src" / "experiment_artifacts.py"]
    hashes = {}
    for source in sources:
        relative = source.relative_to(root)
        data = source.read_bytes()
        target = run / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        hashes[relative.as_posix()] = hashlib.sha256(data).hexdigest()
    def git_read(*args):
        try:
            return subprocess.run(["git", "-C", str(root), *args], check=True,
                                  capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    save_config_json(run, {
        "figure": figure, "requested_seeds": list(seeds),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
        "git_commit": git_read("rev-parse", "HEAD"), "git_status": git_read("status", "--porcelain"),
        "source_sha256": hashes,
        "aggregation": "mean of per-training-set RMS; mean/std across seeds",
    }, filename="metadata.json")
    return run

