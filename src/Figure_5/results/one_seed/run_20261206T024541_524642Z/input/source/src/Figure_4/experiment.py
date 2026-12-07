"""experiment.py — Core Figure 4 experiment logic for TD(λ) random walk.

Provides the shared computation kernel used by both single-seed (Figure_4.py)
and multi-seed (Figure_4_seeds.py) experiments: JSON config loading,
training-set generation, (λ, α) grid evaluation, and the 11-λ completion
routine for Figure 5.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrap — add src/ to sys.path so ``import rltd`` works.
# ---------------------------------------------------------------------------
_SRC_ROOT = Path(__file__).resolve().parent.parent
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import rltd  # noqa: E402

_TRUE_V = rltd.true_values_B_to_F()


# ---------------------------------------------------------------------------
# Config I/O
# ---------------------------------------------------------------------------
def load_config(config_path: str | Path) -> dict:
    """Read experiment parameters from a JSON file.

    Converts ``alpha_grid`` / ``lambda_grid`` to numpy arrays and derives
    the ``seeds`` list from ``n_seeds``.
    """
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)

    cfg["alpha_grid"] = np.asarray(cfg["alpha_grid"], dtype=float)
    cfg["lambda_grid"] = np.asarray(cfg["lambda_grid"], dtype=float)
    cfg["seeds"] = list(range(cfg["n_seeds"]))
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    for name in ("n_sets", "sequences_per_set", "n_seeds"):
        if not isinstance(cfg[name], int) or cfg[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not np.isfinite(cfg["w_init"]):
        raise ValueError("w_init must be finite")
    for name in ("lambda_grid", "alpha_grid"):
        grid = np.asarray(cfg[name], dtype=float)
        if grid.ndim != 1 or not len(grid) or not np.all(np.isfinite(grid)):
            raise ValueError(f"{name} must be a nonempty finite vector")
        if np.any(grid < 0) or (name == "lambda_grid" and np.any(grid > 1)):
            raise ValueError(f"Invalid {name} range")
        if any(np.any(np.isclose(grid[i + 1:], v, atol=1e-9, rtol=0))
               for i, v in enumerate(grid)):
            raise ValueError(f"{name} contains duplicate coordinates")


def make_training_sets(seed, cfg):
    rng = np.random.default_rng(seed)
    return [[rltd.generate_random_walk_episode(rng)
             for _ in range(cfg["sequences_per_set"])] for _ in range(cfg["n_sets"])]


# ---------------------------------------------------------------------------
# Core experiment (single seed)
# ---------------------------------------------------------------------------
def run_figure4_grid(
    seed: int, cfg: dict, *, training_sets=None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the Figure 4 protocol for one RNG seed.

    For every (λ, α) pair in the grid, generates ``n_sets`` training sets
    of ``sequences_per_set`` episodes each, trains from w_init using
    per-sequence TD(λ), and records the mean RMS error over B–F.

    Returns (L, A, E) where E[i_lam, j_alpha] is the averaged RMS error.
    """
    validate_config(cfg)
    A = np.asarray(cfg["alpha_grid"], dtype=float)
    L = np.asarray(cfg["lambda_grid"], dtype=float)
    w_init = float(cfg["w_init"])
    E = np.zeros((len(L), len(A)), dtype=float)

    sets = make_training_sets(seed, cfg) if training_sets is None else training_sets
    if len(sets) != cfg["n_sets"] or any(len(s) != cfg["sequences_per_set"] for s in sets):
        raise ValueError("Training sets do not match the configuration")

    for i_lam, lam in enumerate(L):
        for j_a, alpha in enumerate(A):
            errs = []
            for training_set in sets:
                w = np.full(5, w_init, dtype=float)
                for states, _z in training_set:
                    w = rltd.td_lambda_on_episode(
                        w, states, alpha=float(alpha), lam=float(lam), update="sequence",
                    )
                errs.append(rltd.rms_error_B_to_F(w, _TRUE_V))
            E[i_lam, j_a] = float(np.mean(errs))

    return L, A, E


# ---------------------------------------------------------------------------
# Full 11-λ grid (for Figure 5)
# ---------------------------------------------------------------------------
def compute_full_lambda_grid(
    seeds: Sequence[int],
    cfg: dict,
    L: np.ndarray,
    A: np.ndarray,
    E_mean: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extend an 8-λ result to the full 11-point grid needed by Figure 5.

    Reuses rows already present in *E_mean* and only computes the missing λ
    values by re-running the experiment across all *seeds*.
    """
    L, A, E_mean = np.asarray(L), np.asarray(A), np.asarray(E_mean)
    validate_config(dict(cfg, lambda_grid=L, alpha_grid=A))
    if E_mean.shape != (len(L), len(A)) or not np.all(np.isfinite(E_mean)):
        raise ValueError("Mean errors must be finite and match the grid")
    if not len(seeds):
        raise ValueError("At least one seed is required")
    L_full = np.linspace(0.0, 1.0, 11)
    L_missing = np.array(
        [lam for lam in L_full if not np.any(np.abs(L - lam) < 1e-9)]
    )

    if len(L_missing) == 0:
        order = [np.flatnonzero(np.isclose(L, lam, atol=1e-9, rtol=0))[0]
                 for lam in L_full]
        return L_full, E_mean[order]

    print(f"Computing {len(L_missing)} missing λ values: {L_missing}")

    cfg_miss = dict(cfg)
    cfg_miss["lambda_grid"] = L_missing
    cfg_miss["alpha_grid"] = A

    Es_missing = []
    for seed in seeds:
        print(f"  seed {seed}", end="", flush=True)
        _, _, E_seed = run_figure4_grid(seed, cfg_miss)
        Es_missing.append(E_seed)

    Es_missing = np.stack(Es_missing, axis=0)
    E_mean_missing = Es_missing.mean(axis=0)
    print()

    E_mean_full = np.zeros((len(L_full), len(A)), dtype=float)
    for i, lam in enumerate(L_full):
        idx_exist = np.where(np.abs(L - lam) < 1e-9)[0]
        idx_miss = np.where(np.abs(L_missing - lam) < 1e-9)[0]
        if len(idx_exist) > 0:
            E_mean_full[i, :] = E_mean[idx_exist[0], :]
        elif len(idx_miss) > 0:
            E_mean_full[i, :] = E_mean_missing[idx_miss[0], :]

    return L_full, E_mean_full


def compute_full_lambda_samples(seeds, cfg, L, A, Es, *, training_sets_by_seed=None):
    """Complete the grid without discarding per-seed errors or recomputing rows."""
    L, A, Es = np.asarray(L), np.asarray(A), np.asarray(Es)
    check = dict(cfg, lambda_grid=L, alpha_grid=A)
    validate_config(check)
    if Es.shape != (len(seeds), len(L), len(A)) or not np.all(np.isfinite(Es)):
        raise ValueError("Per-seed errors must be finite and match seeds and grid")
    full = np.linspace(0, 1, 11)
    missing = np.array([v for v in full if not np.any(np.isclose(L, v, atol=1e-9, rtol=0))])
    extra = None
    if len(missing):
        extra_cfg = dict(cfg, lambda_grid=missing, alpha_grid=A)
        extra = np.stack([
            run_figure4_grid(seed, extra_cfg, training_sets=training_sets_by_seed[seed])[2]
            if training_sets_by_seed is not None else run_figure4_grid(seed, extra_cfg)[2]
            for seed in seeds
        ])
    completed = np.empty((len(seeds), len(full), len(A)))
    for i, lam in enumerate(full):
        match = np.flatnonzero(np.isclose(L, lam, atol=1e-9, rtol=0))
        completed[:, i] = (Es[:, match[0]] if len(match) else
                           extra[:, np.flatnonzero(np.isclose(missing, lam, atol=1e-9, rtol=0))[0]])
    return full, completed
