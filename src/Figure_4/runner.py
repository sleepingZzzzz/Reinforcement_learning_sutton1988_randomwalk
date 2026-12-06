"""Figure 4 CLI and saved-data plotting; training is never needed to redraw."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from experiment import load_config, run_figure4_grid, make_training_sets, compute_full_lambda_samples
from plotting import figures_from_arrays, LAMBDAS_TO_PLOT
from rltd.runlog import create_experiment_run, save_config_json, save_npz

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]


def main(multi=False, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = "multi_seeds" if multi else "one_seed"
    parser.add_argument("--config", type=Path, default=SCRIPT_DIR / "config.json")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "results" / mode)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--plot-lambdas", type=float, nargs="+")
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--full-grid", action="store_true",
                      help="Save the full 11-lambda grid for Figure 5")
    grid.add_argument("--skip-full-grid", action="store_true",
                      help="Skip the default multi-seed full-grid supplement")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    seeds = cfg["seeds"] if multi else [cfg["seed"]]
    requested = LAMBDAS_TO_PLOT if args.plot_lambdas is None else args.plot_lambdas
    if any(np.count_nonzero(np.isclose(cfg["lambda_grid"], v, atol=1e-9, rtol=0)) != 1 for v in requested):
        parser.error("Requested plot lambdas are absent; set --plot-lambdas explicitly")
    run = create_experiment_run(args.output_dir, cfg, seeds, 4)
    print(f"Output: {run}", flush=True)
    supplement = args.full_grid or (multi and not args.skip_full_grid)
    summary = {"complete": False, "requested_seeds": seeds, "completed_seeds": [],
               "full_grid_requested": supplement, "full_grid_complete": False}
    arrays, samples, traces, training_sets_by_seed = {}, [], {}, {}
    save_config_json(run, summary, filename="summary.json")
    try:
        for seed in seeds:
            print(f"Running seed {seed}", flush=True)
            sets = make_training_sets(seed, cfg)
            training_sets_by_seed[seed] = sets
            L, A, E = run_figure4_grid(seed, cfg, training_sets=sets)
            samples.append(E)
            traces[str(seed)] = [[{"states": states, "outcome": int(z)} for states, z in s] for s in sets]
            summary["completed_seeds"].append(seed)
            Es = np.stack(samples)
            arrays = dict(L=L, A=A, Es=Es, seeds=np.asarray(summary["completed_seeds"]),
                          E_mean=Es.mean(axis=0), E_std=Es.std(axis=0))
            save_npz(run, arrays)
            save_config_json(run, traces, filename="training_sets.json")
            save_config_json(run, summary, filename="summary.json")
            if not np.all(np.isfinite(Es)):
                raise ValueError("Non-finite errors; saved diagnostics cannot be promoted")
        if supplement:
            full, full_samples = compute_full_lambda_samples(
                seeds, cfg, L, A, Es, training_sets_by_seed=training_sets_by_seed)
            if not np.all(np.isfinite(full_samples)):
                raise ValueError("Non-finite errors in the full-lambda supplement")
            save_npz(run, dict(L=full, A=A, Es=full_samples, seeds=np.asarray(seeds),
                     E_mean=full_samples.mean(axis=0), E_std=full_samples.std(axis=0),
                     n_seeds=len(seeds), n_sets=cfg["n_sets"],
                     sequences_per_set=cfg["sequences_per_set"], w_init=cfg["w_init"]),
                     filename="figure5_grid.npz")
            summary["full_grid_complete"] = True
        summary["complete"] = True
        save_config_json(run, summary, filename="summary.json")
    except Exception as exc:
        summary["error"] = str(exc)
        save_config_json(run, summary, filename="summary.json")
        raise
    figs = figures_from_arrays(arrays, lambdas=args.plot_lambdas)
    for name, fig in figs.items():
        fig.savefig(run / f"{name}.png", dpi=150)
    if not args.no_show:
        plt.show()
    for fig in figs.values():
        plt.close(fig)
    print(f"Results saved to {run}")
