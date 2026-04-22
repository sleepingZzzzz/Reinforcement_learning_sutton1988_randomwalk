"""Figure_4.py — Reproduce Sutton (1988) Figure 4 (single-seed).

Single-seed entry point: loads the shared config, runs the (λ, α) grid
experiment once, generates a heatmap and paper-style curve plots, and
saves all artefacts to results/.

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

from experiment import load_config, run_figure4_grid  # noqa: E402
from plotting import plot_figure4_curves, plot_error_heatmap  # noqa: E402


def main():
    cfg = load_config(SCRIPT_DIR / "config.json")
    seed = cfg["seed"]

    print(f"Running Figure 4 (seed={seed}) ...")
    L, A, E = run_figure4_grid(seed, cfg)
    print(f"  E shape: {E.shape}, λ: {L}, α: [{A[0]}, {A[-1]}]")

    fig_heat = plot_error_heatmap(L, A, E, title="Figure 4 — error heatmap")
    fig_curves = plot_figure4_curves(L, A, E, title="Figure 4 — error vs α")
    fig_paper = plot_figure4_curves(
        L, A, E,
        title="Figure 4 — error vs α (y-lim 0–0.7)",
        ylim=(0.0, 0.7),
    )

    results_dir = SCRIPT_DIR / "results" / "one_seed"
    npz_dir = results_dir / "npz"
    results_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(exist_ok=True)

    fig_heat.savefig(results_dir / "figure4_heatmap.png", dpi=150)
    fig_curves.savefig(results_dir / "figure4_full.png", dpi=150)
    fig_paper.savefig(results_dir / "figure4_ylim.png", dpi=150)
    np.savez(npz_dir / "figure4_data.npz", L=L, A=A, E=E)

    print(f"Results saved to {results_dir}")
    plt.show()


if __name__ == "__main__":
    main()
