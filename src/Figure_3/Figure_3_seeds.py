"""Run Figure 3 over multiple seeds, preserving per-training-set diagnostics."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from experiment import (  # noqa: E402
    load_config, run_figure3, create_run_directory, save_run_results,
)
from plotting import plot_figure3  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SCRIPT_DIR / "config.json")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR.parents[1] / "Records" / "Figure_3" / "multi_seeds")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    seeds = cfg["seeds"]
    if not seeds:
        raise ValueError("n_seeds must be positive")
    run_dir = create_run_directory(args.output_dir, cfg, seeds)
    print(f"Output: {run_dir}", flush=True)
    print(f"alpha={cfg['alpha']}, residual_tol={cfg['residual_tol']}, seeds={len(seeds)}")
    results = []
    t0 = time.perf_counter()
    for index, seed in enumerate(seeds):
        print(f"seed {seed} ({index + 1}/{len(seeds)})", flush=True)
        result = run_figure3(seed, cfg)
        results.append(result)
        # Preserve completed seeds even if a later seed fails or the run is interrupted.
        save_run_results(run_dir, results, seeds)
        elapsed = time.perf_counter() - t0
        print(f"elapsed={elapsed:.1f}s, ETA={elapsed / (index + 1) * (len(seeds) - index - 1):.1f}s")
        if not result.complete:
            raise SystemExit(f"Incomplete seed {seed}; diagnostics saved to {run_dir}. No result plots generated.")

    Es = np.stack([r.E for r in results])
    E_mean, E_std = Es.mean(axis=0), Es.std(axis=0)
    figures = {
        "figure3_mean_std_full.png": plot_figure3(
            results[0].L, E_mean, E_std, show_band=True,
            title=f"Figure 3 - mean +/- 1 std ({len(seeds)} seeds, full range)",
        ),
        "figure3_mean_std_ylim.png": plot_figure3(
            results[0].L, E_mean, E_std, show_band=True, ylim=(0.0, 0.35),
            title=f"Figure 3 - mean +/- 1 std ({len(seeds)} seeds, y-lim 0-0.35)",
        ),
        "figure3_mean_only.png": plot_figure3(
            results[0].L, E_mean, title=f"Figure 3 - mean only ({len(seeds)} seeds)",
        ),
    }
    for name, fig in figures.items():
        fig.savefig(run_dir / name, dpi=150)
    print(f"All results saved to {run_dir}")
    if not args.no_show:
        plt.show()
    for fig in figures.values():
        plt.close(fig)


if __name__ == "__main__":
    main()
