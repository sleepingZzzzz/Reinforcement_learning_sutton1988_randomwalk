"""Figure_5.py — Reproduce Sutton (1988) Figure 5 (single-seed, independent).

Independently computes the full (λ, α) error grid with the 11-point λ grid,
extracts the best-α RMS error for each λ, and plots the Figure 5 curve.
Does not depend on any pre-computed Figure 4 data.

Author:  Xiangyun Xiao
Course:  084100251 Reinforcement Learning, Spring 2026
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from experiment import load_config, run_grid, best_alpha_curve  # noqa: E402
from plotting import plot_figure5  # noqa: E402


def main():
    cfg = load_config(SCRIPT_DIR / "config.json")
    seed = cfg["seed"]

    print(f"Running Figure 5 independently (seed={seed}) ...")
    print(f"  λ grid ({len(cfg['lambda_grid'])}): {cfg['lambda_grid']}")
    print(f"  α grid ({len(cfg['alpha_grid'])}): {cfg['alpha_grid']}")

    L, A, E = run_grid(seed, cfg)
    L, best_a, best_e = best_alpha_curve(L, A, E)

    print("\n  λ  →  best α  →  best RMS error")
    print("  " + "-" * 38)
    for i in range(len(L)):
        print(f"  λ={L[i]:.1f}  →  α={best_a[i]:.2f}  →  RMS={best_e[i]:.4f}")

    fig = plot_figure5(
        L, best_e,
        title=f"Figure 5 — best-α error vs λ  (seed={seed}, {cfg['n_sets']} sets)",
    )

    results_dir = SCRIPT_DIR / "results" / "one_seed"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(results_dir / "figure5.png", dpi=150)

    print(f"\nResults saved to {results_dir}")
    plt.show()


if __name__ == "__main__":
    main()
