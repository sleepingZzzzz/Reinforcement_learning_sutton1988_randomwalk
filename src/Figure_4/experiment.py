"""experiment.py — Core Figure 4 experiment logic for TD(λ) random walk.

Provides the shared computation kernel used by both single-seed (Figure_4.py)
and multi-seed (Figure_4_seeds.py) experiments: JSON config loading,
training-set generation, (λ, α) grid evaluation, and the 11-λ completion
routine for Figure 5.

Author:  Xiangyun Xiao
Course:  084100251 Reinforcement Learning, Spring 2026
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

    return cfg


# ---------------------------------------------------------------------------
# Core experiment (single seed)
# ---------------------------------------------------------------------------
def run_figure4_grid(
    seed: int, cfg: dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the Figure 4 protocol for one RNG seed.

    For every (λ, α) pair in the grid, generates ``n_sets`` training sets
    of ``sequences_per_set`` episodes each, trains from w_init using
    per-sequence TD(λ), and records the mean RMS error over B–F.

    Returns (L, A, E) where E[i_lam, j_alpha] is the averaged RMS error.
    """
    rng = np.random.default_rng(seed)
    A = np.asarray(cfg["alpha_grid"], dtype=float)
    L = np.asarray(cfg["lambda_grid"], dtype=float)
    w_init = float(cfg["w_init"])
    E = np.zeros((len(L), len(A)), dtype=float)

    sets = [
        [rltd.generate_random_walk_episode(rng) for _ in range(cfg["sequences_per_set"])]
        for _ in range(cfg["n_sets"])
    ]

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
    L_full = np.linspace(0.0, 1.0, 11)
    L_missing = np.array(
        [lam for lam in L_full if not np.any(np.abs(L - lam) < 1e-9)]
    )

    if len(L_missing) == 0:
        return L_full, E_mean

    print(f"Computing {len(L_missing)} missing λ values: {L_missing}")

    cfg_miss = dict(cfg)
    cfg_miss["lambda_grid"] = L_missing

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
