"""experiment.py — Core Figure 5 experiment logic for TD(λ) random walk.

Provides config loading, the (λ, α) grid evaluation kernel (same protocol
as Figure 4 but with the full 11-point λ grid), and the best-α extraction
routine that converts a Figure 4-style error matrix into the Figure 5 curve.

Author:  Xiangyun Xiao
Course:  084100251 Reinforcement Learning, Spring 2026
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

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
# Core grid experiment (single seed)
# ---------------------------------------------------------------------------
def run_grid(
    seed: int, cfg: dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the Figure 4 protocol for one RNG seed (used by Figure_5.py).

    Identical to Figure_4/experiment.run_figure4_grid but kept local to
    avoid cross-folder import issues.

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
# Best-α extraction (Figure 4 → Figure 5)
# ---------------------------------------------------------------------------
def best_alpha_curve(
    L: np.ndarray, A: np.ndarray, E: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each λ, find the α that minimises the mean RMS error.

    Returns (L, best_alpha, best_error).
    """
    best_err = np.min(E, axis=1)
    best_idx = np.argmin(E, axis=1)
    best_a = A[best_idx]
    return L, best_a, best_err
