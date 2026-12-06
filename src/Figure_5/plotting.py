"""plotting.py — Visualisation helper for the Figure 5 experiment.

Plots the best-α RMS error as a function of λ, reproducing Sutton (1988)
Figure 5.  Shared by both Figure_5.py and Figure_5_rapid.py.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def plot_figure5(
    L: np.ndarray,
    best_err: np.ndarray,
    *,
    title: str = "Figure 5",
    ylim: tuple[float, float] | None = None,
):
    """Plot best-α error vs λ (paper-style Figure 5)."""
    L, best_err = np.asarray(L), np.asarray(best_err)
    if (L.ndim != 1 or not len(L) or best_err.shape != L.shape
            or not np.all(np.isfinite(L)) or not np.all(np.isfinite(best_err))
            or np.any(best_err < 0) or np.any((L < 0) | (L > 1))
            or len(np.unique(L)) != len(L)):
        raise ValueError("Invalid lambda coordinates or error curve")
    order = np.argsort(L)
    L, best_err = L[order], best_err[order]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(L, best_err, "o-", color="black", linewidth=1.8, markersize=5)
    ax.set_xlabel(r"$\lambda$", fontsize=13)
    ax.set_ylabel(r"ERROR using best $\alpha$", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xlim(-0.02, 1.02)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def figure_from_arrays(data):
    seeds = data.get("seeds")
    if seeds is None:
        label = "legacy aggregate; seed identities unavailable"
    elif len(seeds) == 1:
        label = f"seed={int(seeds[0])}"
    else:
        label = f"{len(seeds)} seeds; alpha selected from mean RMS"
    return plot_figure5(data["L"], data["best_error"], title=f"Figure 5 - {label}")
