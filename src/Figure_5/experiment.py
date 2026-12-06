"""Figure 5 grid validation and best-alpha extraction."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

_SRC_ROOT = Path(__file__).resolve().parent.parent
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from Figure_4.experiment import load_config as load_grid_config, run_figure4_grid, make_training_sets


def checked_grid(L, A, E, *, full_grid=False):
    L, A, E = np.asarray(L, dtype=float), np.asarray(A, dtype=float), np.asarray(E, dtype=float)
    for name, values in (("lambda", L), ("alpha", A)):
        if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must be a nonempty finite vector")
        if np.any(values < 0) or (name == "lambda" and np.any(values > 1)):
            raise ValueError(f"Invalid {name} range")
        if any(np.any(np.isclose(values[i+1:], v, atol=1e-9, rtol=0)) for i, v in enumerate(values)):
            raise ValueError(f"Duplicate {name} coordinates")
    if E.shape != (len(L), len(A)) or not np.all(np.isfinite(E)) or np.any(E < 0):
        raise ValueError("RMS matrix must be finite, nonnegative and match the grid")
    rows, cols = np.argsort(L), np.argsort(A)
    L, A, E = L[rows], A[cols], E[np.ix_(rows, cols)]
    if full_grid and (len(L) != 11 or not np.allclose(L, np.linspace(0, 1, 11), atol=1e-9, rtol=0)):
        raise ValueError("Figure 5 requires all 11 lambdas; compute Figure 4 with --full-grid")
    return L, A, E, rows, cols


def load_config(path):
    cfg = load_grid_config(path)
    checked_grid(cfg["lambda_grid"], cfg["alpha_grid"],
                 np.zeros((len(cfg["lambda_grid"]), len(cfg["alpha_grid"]))), full_grid=True)
    return cfg


def run_grid(seed, cfg, *, training_sets=None):
    return run_figure4_grid(seed, cfg, training_sets=training_sets)


def best_alpha_curve(L, A, E):
    L, A, E, _, _ = checked_grid(L, A, E)
    idx = np.argmin(E, axis=1)
    return L, A[idx], E[np.arange(len(L)), idx]


def derive_curve(data, *, full_grid=True):
    """Select alpha after averaging seeds; exact ties choose the smallest alpha."""
    mean = np.asarray(data["E_mean"])
    L, A, mean, rows, cols = checked_grid(data["L"], data["A"], mean, full_grid=full_grid)
    result = dict(L=L, A=A, E_mean=mean)
    if "Es" in data:
        samples = np.asarray(data["Es"])
        seeds = np.asarray(data["seeds"])
        if (seeds.ndim != 1 or not len(seeds) or not np.issubdtype(seeds.dtype, np.integer)
                or np.any(seeds < 0) or len(np.unique(seeds)) != len(seeds)):
            raise ValueError("Explicit unique integer seeds are required")
        if samples.shape != (len(seeds), len(rows), len(cols)):
            raise ValueError("Per-seed grid shape mismatch")
        if not np.all(np.isfinite(samples)) or np.any(samples < 0):
            raise ValueError("Invalid per-seed RMS values")
        samples = samples[:, rows][:, :, cols]
        if not np.allclose(samples.mean(axis=0), mean, atol=1e-12, rtol=1e-12):
            raise ValueError("Mean does not match per-seed errors")
        if "E_std" in data:
            std = np.asarray(data["E_std"])
            if std.shape != (len(rows), len(cols)) or not np.allclose(
                    std[np.ix_(rows, cols)], samples.std(axis=0), atol=1e-12, rtol=1e-12):
                raise ValueError("Standard deviation does not match per-seed errors")
        result.update(Es=samples, seeds=seeds, E_std=samples.std(axis=0))
    idx = np.argmin(mean, axis=1)
    result.update(best_index=idx, best_alpha=A[idx], best_error=mean[np.arange(len(L)), idx])
    result["tie_mask"] = mean == result["best_error"][:, None]
    if "Es" in result:
        selected = result["Es"][:, np.arange(len(L)), idx]
        result.update(selected_seed_errors=selected, selected_seed_std=selected.std(axis=0))
    return result
