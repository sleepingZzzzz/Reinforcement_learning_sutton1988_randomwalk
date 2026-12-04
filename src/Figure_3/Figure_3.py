"""Run the single-seed Figure 3 experiment with saved convergence diagnostics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR.parents[1] / "Records" / "Figure_3" / "one_seed")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    seed = cfg["seed"]
    run_dir = create_run_directory(args.output_dir, cfg, [seed])
    print(f"Running Figure 3 (seed={seed}) ...", flush=True)
    print(f"alpha={cfg['alpha']}, residual_tol={cfg['residual_tol']}, max_epochs={cfg['max_epochs']}")
    print(f"Output: {run_dir}", flush=True)

    result = run_figure3(seed, cfg)
    save_run_results(run_dir, [result], [seed])
    for i, lam in enumerate(result.L):
        count = int(np.count_nonzero(result.status[i] == "converged"))
        rms = f"{result.E[i]:.8f}" if count == cfg["n_sets"] else "INCOMPLETE"
        print(
            f"lambda={lam:.1f}: RMS={rms}, converged={count}/{cfg['n_sets']}, "
            f"mean epochs={result.epochs[i].mean():.1f}, "
            f"max residual={result.residual_norm[i].max():.3e}"
        )
    if not result.complete:
        raise SystemExit(f"Incomplete experiment; diagnostics saved to {run_dir}. No result plot generated.")

    fig = plot_figure3(
        result.L, result.E,
        title=f"Figure 3 - RMS at convergence (seed={seed}, {cfg['n_sets']} sets)",
    )
    fig.savefig(run_dir / "figure3.png", dpi=150)
    print(f"Results saved to {run_dir}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
