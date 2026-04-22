"""plotting.py — Visualisation helpers for the Figure 4 experiments.

Provides paper-style curve plots (with optional ±1 std error bands for
multi-seed runs) and error / sensitivity heatmaps.  Shared by both
Figure_4.py and Figure_4_seeds.py.

Author:  Xiangyun Xiao
Course:  084100251 Reinforcement Learning, Spring 2026
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

LAMBDAS_TO_PLOT = (0.0, 0.3, 0.8, 1.0)


def plot_figure4_curves(
    L: np.ndarray,
    A: np.ndarray,
    E_mean: np.ndarray,
    E_std: np.ndarray | None = None,
    *,
    lambdas_to_plot=LAMBDAS_TO_PLOT,
    show_band: bool = False,
    title: str = "Figure 4",
    ylim: tuple[float, float] | None = None,
):
    """Plot RMS error vs α for selected λ values, with optional ±1 std bands."""
    fig, ax = plt.subplots(figsize=(7.6, 4.4))

    for lam in lambdas_to_plot:
        i = int(np.argmin(np.abs(L - lam)))
        lam_actual = float(L[i])
        y = E_mean[i, :]

        label = f"λ = {lam_actual:g}"
        if abs(lam_actual - 1.0) < 1e-12:
            label += " (Widrow-Hoff)"

        ax.plot(A, y, marker="o", linewidth=1.8, markersize=3.5, label=label)

        if show_band and E_std is not None:
            s = E_std[i, :]
            ax.fill_between(A, np.maximum(y - s, 0), y + s, alpha=0.18)

    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel("Average RMS error (B-F)")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()
    if ylim is not None:
        ax.set_ylim(*ylim)
    fig.tight_layout()
    return fig


def plot_error_heatmap(
    L: np.ndarray,
    A: np.ndarray,
    E: np.ndarray,
    *,
    title: str = "Figure 4 (heatmap)",
    vmax: float | None = None,
    cmap: str = "viridis",
    colorbar_label: str = "Average RMS error (B-F)",
):
    """Heatmap of a scalar matrix over the (λ, α) grid.

    Works for both the mean-error heatmap (cmap='viridis') and the
    seed-sensitivity heatmap (cmap='magma', colorbar_label='Std ...').
    """
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    im = ax.imshow(
        E,
        origin="lower",
        aspect="auto",
        extent=[A.min(), A.max(), L.min(), L.max()],
        cmap=cmap,
        vmax=vmax,
    )
    fig.colorbar(im, ax=ax, label=colorbar_label)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\lambda$")
    ax.set_title(title)
    fig.tight_layout()
    return fig
