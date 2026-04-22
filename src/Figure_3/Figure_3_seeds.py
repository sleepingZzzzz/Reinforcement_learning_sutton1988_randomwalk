"""Figure_3_seeds.py — Multi-seed sensitivity analysis for Sutton (1988) Figure 3.

Runs the Figure 3 convergence protocol across independent random seeds
(default 100), aggregates mean ± std of the converged RMS error, and
produces curve plots with error bands.  Results are saved to
results/multi_seeds/.

Author:  Xiangyun Xiao
Course:  084100251 Reinforcement Learning, Spring 2026
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from experiment import load_config, run_figure3  # noqa: E402
from plotting import plot_figure3  # noqa: E402


def main():
    cfg = load_config(SCRIPT_DIR / "config.json")
    seeds = cfg["seeds"]
    n_seeds = len(seeds)

    L = cfg["lambda_grid"]
    print(f"λ grid ({len(L)}): {L}")
    print(f"α={cfg['alpha']}, tol={cfg['tol']}, max_epochs={cfg['max_epochs']}")
    print(f"seeds: {seeds[0]}..{seeds[-1]} ({n_seeds} total)")

    # --- Phase 1: Run all seeds with timing ------------------------------
    Es = np.zeros((n_seeds, len(L)), dtype=float)

    t0 = time.perf_counter()
    for idx, seed in enumerate(seeds):
        t_seed = time.perf_counter()
        print(f"seed {seed} ({idx+1}/{n_seeds})", end=" ... ", flush=True)
        _, E, _ = run_figure3(seed, cfg)
        Es[idx] = E
        elapsed = time.perf_counter() - t_seed
        total_elapsed = time.perf_counter() - t0
        eta = total_elapsed / (idx + 1) * (n_seeds - idx - 1)
        print(f"{elapsed:.1f}s  (total: {total_elapsed:.0f}s, ETA: {eta:.0f}s)")

    E_mean = Es.mean(axis=0)
    E_std = Es.std(axis=0)

    total_time = time.perf_counter() - t0
    print(f"\nDone in {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"mean RMS range: {float(E_mean.min()):.4f} .. {float(E_mean.max()):.4f}")
    print(f"std  RMS range: {float(E_std.min()):.4f} .. {float(E_std.max()):.4f}")

    # --- Phase 2: Plots --------------------------------------------------
    fig_band = plot_figure3(
        L, E_mean, E_std, show_band=True,
        title=f"Figure 3 — mean ± 1 std ({n_seeds} seeds, full range)",
    )
    fig_band_ylim = plot_figure3(
        L, E_mean, E_std, show_band=True, ylim=(0.0, 0.35),
        title=f"Figure 3 — mean ± 1 std ({n_seeds} seeds, y-lim 0–0.35)",
    )
    fig_mean = plot_figure3(
        L, E_mean,
        title=f"Figure 3 — mean only ({n_seeds} seeds)",
    )

    # --- Phase 3: Save results -------------------------------------------
    results_dir = SCRIPT_DIR / "results" / "multi_seeds"
    results_dir.mkdir(parents=True, exist_ok=True)

    fig_band.savefig(results_dir / "figure3_mean_std_full.png", dpi=150)
    fig_band_ylim.savefig(results_dir / "figure3_mean_std_ylim.png", dpi=150)
    fig_mean.savefig(results_dir / "figure3_mean_only.png", dpi=150)

    print(f"\nAll results saved to {results_dir}")
    plt.show()


if __name__ == "__main__":
    main()
