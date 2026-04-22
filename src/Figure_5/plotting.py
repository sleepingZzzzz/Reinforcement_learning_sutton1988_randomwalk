"""plotting.py — Visualisation helper for the Figure 5 experiment.

Plots the best-α RMS error as a function of λ, reproducing Sutton (1988)
Figure 5.  Shared by both Figure_5.py and Figure_5_rapid.py.

Author:  Xiangyun Xiao
Course:  084100251 Reinforcement Learning, Spring 2026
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
