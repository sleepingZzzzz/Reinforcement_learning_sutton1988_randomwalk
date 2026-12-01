"""Figure 3 training-set-level TD(lambda), convergence diagnostics and run output."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

_SRC_ROOT = Path(__file__).resolve().parent.parent
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import rltd  # noqa: E402

_TRUE_V = rltd.true_values_B_to_F()


@dataclass
class TrainingResult:
    weights: np.ndarray
    status: str
    epochs: int
    final_alpha: float
    backoffs: int
    residual_norm: float
    last_update_norm: float


@dataclass
class Figure3Result:
    seed: int
    L: np.ndarray
    E: np.ndarray
    weights: np.ndarray
    per_set_rms: np.ndarray
    status: np.ndarray
    epochs: np.ndarray
    final_alpha: np.ndarray
    backoffs: np.ndarray
    residual_norm: np.ndarray
    last_update_norm: np.ndarray
    training_sets: list

    @property
    def complete(self) -> bool:
        return bool(np.all(self.status == "converged"))


def load_config(config_path: str | Path) -> dict:
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    if "tol" in cfg:
        raise ValueError("Legacy 'tol' measures alpha-scaled updates; use an explicit residual_tol.")
    if "residual_tol" not in cfg:
        raise ValueError("Missing residual_tol (infinity norm of the unscaled training-set sum).")
    cfg["lambda_grid"] = np.asarray(cfg["lambda_grid"], dtype=float)
    cfg["seeds"] = list(range(cfg["n_seeds"]))
    return cfg


def make_training_set(rng: np.random.Generator, n_seq: int):
    return [rltd.generate_random_walk_episode(rng) for _ in range(n_seq)]


def training_set_update(w: np.ndarray, training_set, lam: float) -> np.ndarray:
    """Return g(w) = sum(delta_t * e_t), without alpha, with w fixed for the set.

    Traces reset at each episode. This is a sum, not an average over episodes
    or transitions; residual_tol is defined on this exact scale.
    """
    total = np.zeros(5, dtype=float)
    for states, _z in training_set:
        e = np.zeros(5, dtype=float)
        for s_t, s_tp1 in zip(states[:-1], states[1:]):
            p_t = rltd.P_of_state(w, s_t)
            p_tp1 = rltd.P_of_state(w, s_tp1)
            e *= lam
            if 0 < s_t < 6:
                e[s_t - 1] += 1.0
            total += (p_tp1 - p_t) * e
    return total


def _validate_training_set(training_set):
    if not training_set:
        raise ValueError("training_set must contain at least one episode")
    for states, outcome in training_set:
        if len(states) < 2 or states[-1] not in (0, 6):
            raise ValueError("Each episode must end at A or G")
        if any(not isinstance(s, (int, np.integer)) or not 0 <= s <= 6 for s in states):
            raise ValueError("States must be integers in 0..6")
        if any(s in (0, 6) for s in states[:-1]):
            raise ValueError("Terminal states may only occur at the end")
        if any(abs(b - a) != 1 for a, b in zip(states[:-1], states[1:])):
            raise ValueError("Each transition must move to a neighboring state")
        if outcome != int(states[-1] == 6):
            raise ValueError("Episode outcome disagrees with its terminal state")


def train_to_convergence(
    training_set, *, alpha, lam, max_epochs, residual_tol, w_init
) -> TrainingResult:
    """Iterate the original batch update, stopping on an unscaled residual.

    The returned residual is evaluated at the returned weights, including on
    failure. epochs counts attempted updates; backoffs counts alpha halvings.
    last_update_norm describes the last attempted TD increment, not a restart.
    """
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    if not np.isfinite(residual_tol) or residual_tol <= 0:
        raise ValueError("residual_tol must be finite and positive")
    if not np.isfinite(lam) or not 0 <= lam <= 1:
        raise ValueError("lambda must lie in [0, 1]")
    if not np.isfinite(w_init):
        raise ValueError("w_init must be finite")
    if not isinstance(max_epochs, (int, np.integer)) or max_epochs < 0:
        raise ValueError("max_epochs must be a nonnegative integer")
    _validate_training_set(training_set)

    w = np.full(5, w_init, dtype=float)
    current_alpha = float(alpha)
    prev_dw_norm = np.inf
    stall_count = backoffs = epochs = 0
    last_update_norm = 0.0

    def residual():
        with np.errstate(over="ignore", invalid="ignore"):
            return training_set_update(w, training_set, float(lam))

    g = residual()

    def finish(status):
        norm = float(np.max(np.abs(g))) if np.all(np.isfinite(g)) else float("inf")
        return TrainingResult(
            w.copy(), status, epochs, current_alpha, backoffs, norm, last_update_norm
        )

    if not np.all(np.isfinite(g)):
        return finish("numerical_error")
    if np.max(np.abs(g)) < residual_tol:
        return finish("converged")

    for epochs in range(1, max_epochs + 1):
        with np.errstate(over="ignore", invalid="ignore"):
            dw = current_alpha * g
            w = w + dw
        last_update_norm = float(np.max(np.abs(dw)))
        if not np.all(np.isfinite(w)) or not np.all(np.isfinite(dw)):
            g = residual()
            return finish("numerical_error")

        # Preserve the existing restart and alpha-backoff strategy.
        if np.any(np.abs(w) > 10):
            w = np.full(5, w_init, dtype=float)
            current_alpha *= 0.5
            backoffs += 1
            prev_dw_norm = np.inf
            stall_count = 0
            g = residual()
            if current_alpha == 0:
                return finish("step_size_underflow")
            continue

        g = residual()
        if not np.all(np.isfinite(g)):
            return finish("numerical_error")
        if np.max(np.abs(g)) < residual_tol:
            return finish("converged")

        if last_update_norm > prev_dw_norm * 0.999:
            stall_count += 1
            if stall_count >= 20:
                current_alpha *= 0.5
                backoffs += 1
                stall_count = 0
        else:
            stall_count = 0
        prev_dw_norm = last_update_norm
        if current_alpha == 0:
            return finish("step_size_underflow")

    return finish("max_epochs")


def run_figure3(seed: int, cfg: dict) -> Figure3Result:
    rng = np.random.default_rng(seed)
    L = np.asarray(cfg["lambda_grid"], dtype=float)
    if L.ndim != 1 or not len(L) or not np.all(np.isfinite(L)) or np.any((L < 0) | (L > 1)):
        raise ValueError("lambda_grid must be a nonempty vector in [0, 1]")
    if cfg["n_sets"] < 1 or cfg["sequences_per_set"] < 1:
        raise ValueError("n_sets and sequences_per_set must be positive")

    sets = [make_training_set(rng, cfg["sequences_per_set"]) for _ in range(cfg["n_sets"])]
    shape = (len(L), len(sets))
    weights = np.empty((*shape, 5))
    per_set_rms = np.empty(shape)
    status = np.empty(shape, dtype="<U24")
    epochs = np.empty(shape, dtype=np.int64)
    final_alpha = np.empty(shape)
    backoffs = np.empty(shape, dtype=np.int64)
    residual_norm = np.empty(shape)
    last_update_norm = np.empty(shape)

    for i, lam in enumerate(L):
        for j, training_set in enumerate(sets):
            result = train_to_convergence(
                training_set, alpha=cfg["alpha"], lam=float(lam),
                max_epochs=cfg["max_epochs"], residual_tol=cfg["residual_tol"],
                w_init=cfg["w_init"],
            )
            weights[i, j] = result.weights
            with np.errstate(over="ignore", invalid="ignore"):
                per_set_rms[i, j] = rltd.rms_error_B_to_F(result.weights, _TRUE_V)
            for name, array in (
                ("status", status), ("epochs", epochs), ("final_alpha", final_alpha),
                ("backoffs", backoffs), ("residual_norm", residual_norm),
                ("last_update_norm", last_update_norm),
            ):
                array[i, j] = getattr(result, name)

    # Keep failed samples in diagnostics; never silently drop them from an average.
    E = np.full(len(L), np.nan)
    valid = np.all(status == "converged", axis=1)
    E[valid] = per_set_rms[valid].mean(axis=1)
    return Figure3Result(
        int(seed), L, E, weights, per_set_rms, status, epochs,
        final_alpha, backoffs, residual_norm, last_update_norm, sets
    )


def create_run_directory(parent: Path, cfg: dict, seeds) -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = rltd.make_run_dir(Path(parent), run_id=run_id)
    rltd.save_config_json(run_dir, cfg)
    root = _SRC_ROOT.parent

    def git_read(*args):
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *args], capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=5, check=True,
            )
            return result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    hashes = {}
    sources = sorted(Path(__file__).parent.glob("*.py")) + sorted((_SRC_ROOT / "rltd").glob("*.py"))
    for source in sources:
        rel = source.relative_to(root)
        data = source.read_bytes()
        dest = run_dir / "source" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        hashes[rel.as_posix()] = hashlib.sha256(data).hexdigest()
    rltd.save_config_json(run_dir, {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "requested_seeds": [int(seed) for seed in seeds],
        "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
        "git_commit": git_read("rev-parse", "HEAD"),
        "git_status": git_read("status", "--porcelain"),
        "source_sha256": hashes,
        "residual_definition": "max(abs(sum_over_episodes_and_transitions(delta * trace)))",
        "array_axes": ["seed", "lambda", "training_set", "state (weights only)"],
        "aggregation": "mean of per-training-set RMS; invalid lambda rows are NaN",
    }, filename="metadata.json")
    return run_dir


def save_run_results(run_dir: Path, results: list[Figure3Result], requested_seeds):
    if not results:
        raise ValueError("No results to save")
    L = results[0].L
    if any(not np.array_equal(result.L, L) for result in results):
        raise ValueError("All results must use the same lambda grid")
    arrays = {"L": L, "seeds": np.array([r.seed for r in results], dtype=np.int64)}
    arrays["Es"] = np.stack([r.E for r in results])
    arrays["E_mean"] = arrays["Es"].mean(axis=0)
    arrays["E_std"] = arrays["Es"].std(axis=0)
    for name in (
        "weights", "per_set_rms", "status", "epochs", "final_alpha",
        "backoffs", "residual_norm", "last_update_norm",
    ):
        arrays[name] = np.stack([getattr(r, name) for r in results])
    rltd.save_npz(run_dir, arrays)
    rltd.save_config_json(run_dir, {
        str(r.seed): [
            [{"states": list(states), "outcome": int(z)} for states, z in training_set]
            for training_set in r.training_sets
        ] for r in results
    }, filename="training_sets.json")
    statuses, counts = np.unique(arrays["status"], return_counts=True)
    all_seeds_finished = [r.seed for r in results] == list(requested_seeds)
    rltd.save_config_json(run_dir, {
        "all_seeds_finished": all_seeds_finished,
        "complete": all_seeds_finished and all(r.complete for r in results),
        "completed_seeds": [r.seed for r in results],
        "requested_seeds": list(requested_seeds),
        "status_counts": {str(k): int(v) for k, v in zip(statuses, counts)},
        "converged_sets_per_seed_lambda": (arrays["status"] == "converged").sum(axis=2),
    }, filename="summary.json")
