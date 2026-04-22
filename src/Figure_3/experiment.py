"""experiment.py — Core Figure 3 experiment logic for TD(λ) random walk.

Implements the Figure 3 protocol from Sutton (1988): for each training set
the weight vector is updated repeatedly (across multiple epochs) until
convergence, then the RMS error at convergence is recorded.  This differs
from the Figure 4 protocol where each training set is presented only once.

The convergence loop uses an adaptive learning-rate mechanism that detects
divergence (|w| explosion) and oscillation (|Δw| stalling), automatically
halving α when either occurs.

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

    Converts ``lambda_grid`` to a numpy array and derives ``seeds`` from
    ``n_seeds``.
    """
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)

    cfg["lambda_grid"] = np.asarray(cfg["lambda_grid"], dtype=float)
    cfg["seeds"] = list(range(cfg["n_seeds"]))

    return cfg


# ---------------------------------------------------------------------------
# Training-set generation
# ---------------------------------------------------------------------------
def make_training_set(rng: np.random.Generator, n_seq: int):
    return [rltd.generate_random_walk_episode(rng) for _ in range(n_seq)]


# ---------------------------------------------------------------------------
# Convergence training (Figure 3 protocol)
# ---------------------------------------------------------------------------
def train_to_convergence(training_set, *, alpha, lam, max_epochs, tol, w_init):
    """Inline TD(λ) with adaptive α, handling divergence and oscillation."""
    w = np.full(5, w_init, dtype=float)
    current_alpha = alpha
    prev_dw_norm = np.inf
    stall_count = 0

    for epoch in range(max_epochs):
        total_dw = np.zeros(5, dtype=float)

        for states, _z in training_set:
            e = np.zeros(5, dtype=float)
            for t in range(len(states) - 1):
                s_t = states[t]
                s_tp1 = states[t + 1]

                p_t = 0.0 if s_t == 0 else (1.0 if s_t == 6 else w[s_t - 1])
                p_tp1 = 0.0 if s_tp1 == 0 else (1.0 if s_tp1 == 6 else w[s_tp1 - 1])

                delta = p_tp1 - p_t
                e *= lam
                if 0 < s_t < 6:
                    e[s_t - 1] += 1.0
                total_dw += current_alpha * delta * e

        w += total_dw
        dw_norm = np.max(np.abs(total_dw))

        if dw_norm < tol:
            return w, epoch + 1

        if np.any(np.abs(w) > 10):
            w = np.full(5, w_init, dtype=float)
            current_alpha *= 0.5
            prev_dw_norm = np.inf
            stall_count = 0
            continue

        if dw_norm > prev_dw_norm * 0.999:
            stall_count += 1
            if stall_count >= 20:
                current_alpha *= 0.5
                stall_count = 0
        else:
            stall_count = 0

        prev_dw_norm = dw_norm

    return w, max_epochs


# ---------------------------------------------------------------------------
# Run Figure 3 for a single seed
# ---------------------------------------------------------------------------
def run_figure3(
    seed: int, cfg: dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the full Figure 3 convergence experiment for one RNG seed.

    Returns (L, E, avg_epochs) where E[i] is the mean converged RMS error
    for λ_i, and avg_epochs[i] is the mean number of epochs to converge.
    """
    rng = np.random.default_rng(seed)
    L = np.asarray(cfg["lambda_grid"], dtype=float)
    w_init = float(cfg["w_init"])
    alpha = float(cfg["alpha"])
    max_epochs = int(cfg["max_epochs"])
    tol = float(cfg["tol"])

    sets = [make_training_set(rng, cfg["sequences_per_set"]) for _ in range(cfg["n_sets"])]

    E = np.zeros(len(L), dtype=float)
    avg_epochs = np.zeros(len(L), dtype=float)

    for i_lam, lam in enumerate(L):
        errs = []
        eps = []
        for training_set in sets:
            w_conv, n_ep = train_to_convergence(
                training_set,
                alpha=alpha, lam=float(lam),
                max_epochs=max_epochs, tol=tol, w_init=w_init,
            )
            errs.append(rltd.rms_error_B_to_F(w_conv, _TRUE_V))
            eps.append(n_ep)
        E[i_lam] = float(np.mean(errs))
        avg_epochs[i_lam] = float(np.mean(eps))

    return L, E, avg_epochs
