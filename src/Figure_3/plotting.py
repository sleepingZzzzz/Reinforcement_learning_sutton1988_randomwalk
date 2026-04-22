"""plotting.py — Visualisation helper for the Figure 3 experiments.

Plots the converged RMS error as a function of λ with an optional ±1 std
error band and a Widrow-Hoff (λ=1) baseline.  Shared by both Figure_3.py
and Figure_3_seeds.py.

Author:  Xiangyun Xiao
Course:  084100251 Reinforcement Learning, Spring 2026
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def plot_figure3(
    L: np.ndarray,
    E_mean: np.ndarray,
    E_std: np.ndarray | None = None,
    *,
    show_band: bool = False,
    title: str = "Figure 3",
    ylim: tuple[float, float] | None = None,
):
    """Plot converged RMS error vs λ, with optional ±1 std band."""
    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    ax.plot(L, E_mean, "o-", color="black", linewidth=1.8, markersize=5,
            label=r"TD($\lambda$) mean")

    if show_band and E_std is not None:
        ax.fill_between(
            L,
            np.maximum(E_mean - E_std, 0),
            E_mean + E_std,
            color="gray", alpha=0.25, label=r"$\pm$ 1 std",
        )

    wh_err = float(E_mean[-1])
    ax.axhline(y=wh_err, color="red", linestyle="--", linewidth=1, alpha=0.6,
               label=f"Widrow-Hoff (λ=1): {wh_err:.4f}")

    ax.set_xlabel(r"$\lambda$", fontsize=13)
    ax.set_ylabel("RMS error at convergence", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xlim(-0.02, 1.02)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig
