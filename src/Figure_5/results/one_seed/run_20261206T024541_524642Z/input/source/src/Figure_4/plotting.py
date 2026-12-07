"""plotting.py — Visualisation helpers for the Figure 4 experiments.

Provides paper-style curve plots (with optional ±1 std error bands for
multi-seed runs) and error / sensitivity heatmaps.  Shared by both
Figure_4.py and Figure_4_seeds.py.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

LAMBDAS_TO_PLOT = (0.0, 0.3, 0.8, 1.0)


def checked_grid(L, A, E):
    L, A, E = np.asarray(L), np.asarray(A), np.asarray(E)
    for values in (L, A):
        if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
            raise ValueError("Grid coordinates must be nonempty finite vectors")
        if len(np.unique(values)) != len(values):
            raise ValueError("Grid coordinates must be unique")
    if E.shape != (len(L), len(A)) or not np.all(np.isfinite(E)):
        raise ValueError("Error matrix must be finite and match the grid")
    return L, A, E


def cell_edges(values):
    if len(values) == 1:
        return np.array([values[0] - 0.025, values[0] + 0.025])
    mids = (values[:-1] + values[1:]) / 2
    return np.r_[values[0] - (mids[0] - values[0]), mids,
                 values[-1] + (values[-1] - mids[-1])]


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
    L, A, E_mean = checked_grid(L, A, E_mean)
    indices = []
    for lam in lambdas_to_plot:
        found = np.flatnonzero(np.isclose(L, lam, atol=1e-9, rtol=0))
        if len(found) != 1:
            raise ValueError(f"Requested lambda {lam:g} is absent or ambiguous")
        indices.append(int(found[0]))
    if show_band:
        if E_std is None:
            raise ValueError("Standard deviations are required for a band")
        _, _, E_std = checked_grid(L, A, E_std)
        if np.any(E_std < 0):
            raise ValueError("Standard deviations cannot be negative")
    order = np.argsort(A)
    A, E_mean = A[order], E_mean[:, order]
    if E_std is not None:
        E_std = np.asarray(E_std)[:, order]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))

    for i in indices:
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
    L, A, E = checked_grid(L, A, E)
    rows, cols = np.argsort(L), np.argsort(A)
    L, A, E = L[rows], A[cols], E[np.ix_(rows, cols)]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    im = ax.pcolormesh(
        cell_edges(A), cell_edges(L), E, shading="flat",
        cmap=cmap,
        vmax=vmax,
    )
    fig.colorbar(im, ax=ax, label=colorbar_label)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\lambda$")
    ax.set_xticks(A)
    ax.set_yticks(L)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def figures_from_arrays(data, *, lambdas=None, seed_count=None):
    L, A = data["L"], data["A"]
    mean, std = data["E_mean"], data["E_std"]
    count = len(data["seeds"]) if seed_count is None else seed_count
    chosen = LAMBDAS_TO_PLOT if lambdas is None else lambdas
    figs = {}
    try:
        for label, ylim in (("full", None), ("ylim", (0, 0.7))):
            suffix = "; y-lim 0-0.7" if ylim else ""
            figs[f"figure4_{label}"] = plot_figure4_curves(
                L, A, mean, lambdas_to_plot=chosen, ylim=ylim,
                title=f"Figure 4 - mean RMS ({count} seed(s)){suffix}")
            if count > 1:
                figs[f"figure4_band_{label}"] = plot_figure4_curves(
                    L, A, mean, std, lambdas_to_plot=chosen, show_band=True, ylim=ylim,
                    title=f"Figure 4 - mean +/- 1 std ({count} seeds){suffix}")
        figs["figure4_heatmap"] = plot_error_heatmap(L, A, mean)
        if count > 1:
            figs["seed_sensitivity_heatmap"] = plot_error_heatmap(
                L, A, std, title="Seed sensitivity (standard deviation)",
                cmap="magma", colorbar_label="Std of RMS across seeds")
    except Exception:
        for fig in figs.values():
            plt.close(fig)
        raise
    return figs
