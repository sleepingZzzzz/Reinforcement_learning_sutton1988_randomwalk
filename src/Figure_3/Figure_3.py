"""Figure_3.py — Reproduce Sutton (1988) Figure 3 (single-seed).

Single-seed entry point: loads the shared config, trains TD(λ) to
convergence on each training set for every λ, and plots the converged
RMS error curve.  Results are saved to results/one_seed/.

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

from experiment import load_config, run_figure3  # noqa: E402
from plotting import plot_figure3  # noqa: E402


def main():
    cfg = load_config(SCRIPT_DIR / "config.json")
    seed = cfg["seed"]

    print(f"Running Figure 3 (seed={seed}) ...")
    print(f"  α={cfg['alpha']}, tol={cfg['tol']}, max_epochs={cfg['max_epochs']}")
    print(f"  λ grid ({len(cfg['lambda_grid'])}): {cfg['lambda_grid']}")

    L, E, avg_epochs = run_figure3(seed, cfg)

    print("\n  λ  →  RMS error  (avg epochs)")
    print("  " + "-" * 38)
    for i in range(len(L)):
        print(f"  λ={L[i]:.1f}  →  RMS={E[i]:.4f}  ({avg_epochs[i]:.0f} epochs)")

    fig = plot_figure3(
        L, E,
        title=f"Figure 3 — RMS at convergence vs λ  (seed={seed}, {cfg['n_sets']} sets)",
    )

    results_dir = SCRIPT_DIR / "results" / "one_seed"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(results_dir / "figure3.png", dpi=150)

    print(f"\nResults saved to {results_dir}")
    plt.show()


if __name__ == "__main__":
    main()
