"""Figure_4_seeds.py — Multi-seed sensitivity analysis for Sutton (1988) Figure 4.

Runs the Figure 4 protocol across independent random seeds (default 100),
aggregates mean ± std of the RMS error, produces curve plots with error
bands, a seed-sensitivity heatmap, and computes the full 11-λ grid
needed by Figure 5.  All artefacts are saved to results/.

Author:  Xiangyun Xiao
Course:  084100251 Reinforcement Learning, Spring 2026
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from experiment import (  # noqa: E402
    load_config,
    run_figure4_grid,
    compute_full_lambda_grid,
)
from plotting import plot_figure4_curves, plot_error_heatmap  # noqa: E402


def main():
    cfg = load_config(SCRIPT_DIR / "config.json")
    seeds = cfg["seeds"]
    n_seeds = len(seeds)

    # --- Phase 1: Run all seeds ------------------------------------------
    L, A, _ = run_figure4_grid(seeds[0], cfg)
    print(f"lambda_grid: {L}")
    print(f"alpha_grid:  {A}")
    print(f"n_seeds:     {n_seeds}")

    Es = []
    for seed in seeds:
        print(f"running seed {seed}")
        _, _, E = run_figure4_grid(seed, cfg)
        Es.append(E)

    Es = np.stack(Es, axis=0)  # (n_seeds, n_lambda, n_alpha)
    E_mean = Es.mean(axis=0)
    E_std = Es.std(axis=0)

    print(f"Es shape:       {Es.shape}")
    print(f"mean RMS range: {float(E_mean.min()):.4f} .. {float(E_mean.max()):.4f}")
    print(f"std  RMS range: {float(E_std.min()):.4f} .. {float(E_std.max()):.4f}")

    # --- Phase 2: Plots --------------------------------------------------
    fig_band_full = plot_figure4_curves(
        L, A, E_mean, E_std, show_band=True,
        title=f"Figure 4 — mean ± 1 std ({n_seeds} seeds, full y-range)",
    )
    fig_band_ylim = plot_figure4_curves(
        L, A, E_mean, E_std, show_band=True, ylim=(0.0, 0.7),
        title=f"Figure 4 — mean ± 1 std ({n_seeds} seeds, y-lim 0–0.7)",
    )
    fig_mean_full = plot_figure4_curves(
        L, A, E_mean,
        title=f"Figure 4 — mean only ({n_seeds} seeds, full y-range)",
    )
    fig_mean_ylim = plot_figure4_curves(
        L, A, E_mean, ylim=(0.0, 0.7),
        title=f"Figure 4 — mean only ({n_seeds} seeds, y-lim 0–0.7)",
    )
    fig_heatmap = plot_error_heatmap(
        L, A, E_std,
        title="Seed sensitivity heatmap (std)",
        cmap="magma",
        colorbar_label="Std of RMS across seeds",
    )

    # --- Phase 3: Save results -------------------------------------------
    results_dir = SCRIPT_DIR / "results" / "multi_seeds"
    npz_dir = results_dir / "npz"
    results_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(exist_ok=True)

    np.savez(
        npz_dir / "seed_sweep_results.npz",
        L=L, A=A,
        E_mean=E_mean, E_std=E_std, Es=Es,
        n_seeds=n_seeds, n_sets=cfg["n_sets"],
        sequences_per_set=cfg["sequences_per_set"], w_init=cfg["w_init"],
    )

    fig_band_full.savefig(results_dir / "figure4_band_full.png", dpi=150)
    fig_band_ylim.savefig(results_dir / "figure4_band_ylim.png", dpi=150)
    fig_mean_full.savefig(results_dir / "figure4_mean_full.png", dpi=150)
    fig_mean_ylim.savefig(results_dir / "figure4_mean_ylim.png", dpi=150)
    fig_heatmap.savefig(results_dir / "seed_sensitivity_heatmap.png", dpi=150)

    # --- Phase 4: Full 11-λ grid for Figure 5 ----------------------------
    print("\n--- Computing full 11-λ grid for Figure 5 ---")
    L_full, E_mean_full = compute_full_lambda_grid(seeds, cfg, L, A, E_mean)

    np.savez(
        npz_dir / "seed_sweep_results_fig5.npz",
        L=L_full, A=A,
        E_mean=E_mean_full,
        n_seeds=n_seeds, n_sets=cfg["n_sets"],
        sequences_per_set=cfg["sequences_per_set"], w_init=cfg["w_init"],
    )

    print(f"\nAll results saved to {results_dir}")
    plt.show()


if __name__ == "__main__":
    main()
