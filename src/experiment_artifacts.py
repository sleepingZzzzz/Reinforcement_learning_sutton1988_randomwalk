"""Redraw saved experiments or promote a checked run to final results.

Examples:
  python src/experiment_artifacts.py redraw --figure 4 --run-dir Records/...
  python src/experiment_artifacts.py redraw --figure 4 --data legacy_data.npz
  python src/experiment_artifacts.py promote --figure 4 --run-dir Records/...
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_hashes(directory):
    hashes = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symbolic links are not supported: {path}")
        if path.is_file():
            hashes[path.relative_to(directory).as_posix()] = digest(path)
    return hashes


def arrays_from(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_statistics(data, shape):
    require(data["Es"].shape == shape, "Per-seed array shape mismatch")
    for key in ("Es", "E_mean", "E_std"):
        require(np.all(np.isfinite(data[key])), f"Non-finite {key}")
    require(data["E_mean"].shape == shape[1:] and data["E_std"].shape == shape[1:],
            "Aggregate array shape mismatch")
    require(np.all(data["Es"] >= 0) and np.all(data["E_std"] >= 0), "Negative RMS or standard deviation")
    require(np.allclose(data["Es"].mean(axis=0), data["E_mean"], atol=1e-12, rtol=1e-12),
            "Mean does not match per-seed data")
    require(np.allclose(data["Es"].std(axis=0), data["E_std"], atol=1e-12, rtol=1e-12),
            "Standard deviation does not match per-seed data")


def validate_trajectories(traces, seeds, cfg):
    require(set(traces) == {str(s) for s in seeds}, "Trajectory seed list mismatch")
    for seed in seeds:
        sets = traces[str(seed)]
        require(len(sets) == cfg["n_sets"], "Training-set count mismatch")
        for episodes in sets:
            require(len(episodes) == cfg["sequences_per_set"], "Episode count mismatch")
            for episode in episodes:
                states, outcome = episode["states"], episode["outcome"]
                require(len(states) >= 2 and states[0] == 3 and states[-1] in (0, 6),
                        "Invalid episode endpoints")
                require(all(isinstance(s, int) and 1 <= s <= 5 for s in states[:-1]) and
                        all(abs(b - a) == 1 for a, b in zip(states[:-1], states[1:])) and
                        outcome == int(states[-1] == 6), "Invalid random-walk episode")


def validate_sources(run, meta, figure):
    require(bool(meta.get("source_sha256")), "Missing source provenance")
    require(f"src/Figure_{figure}/experiment.py" in meta["source_sha256"], "Wrong figure source")
    for relative, expected in meta["source_sha256"].items():
        source = (run / "source" / relative).resolve()
        require(source.is_relative_to(run / "source"), "Invalid source snapshot path")
        require(digest(source) == expected, f"Source snapshot hash mismatch: {relative}")


def validate_run(run, figure):
    if figure == 5:
        from Figure_5.runner import validate_saved_run
        return validate_saved_run(Path(run))
    run = Path(run).resolve()
    cfg = read_json(run / "config.json")
    meta = read_json(run / "metadata.json")
    summary = read_json(run / "summary.json")
    traces = read_json(run / "training_sets.json")
    data = arrays_from(run / "artifacts.npz")
    require(summary.get("complete") is True, "Run is incomplete")
    seeds = data["seeds"].tolist()
    require(data["seeds"].ndim == 1 and len(seeds) > 0 and len(set(seeds)) == len(seeds),
            "Seeds must be a nonempty unique vector")
    require(seeds == meta["requested_seeds"] == summary["requested_seeds"] == summary["completed_seeds"],
            "Seed lists disagree")
    require(all(isinstance(seed, int) and seed >= 0 for seed in seeds), "Invalid seed values")
    require(seeds == [cfg["seed"]] or seeds == cfg.get("seeds", list(range(cfg["n_seeds"]))),
            "Actual seeds disagree with config")
    require(np.array_equal(data["L"], cfg["lambda_grid"]), "Lambda grid disagrees with config")
    L = data["L"]
    require(L.ndim == 1 and len(L) > 0 and np.all(np.isfinite(L)) and
            np.all((L >= 0) & (L <= 1)) and len(np.unique(L)) == len(L), "Invalid lambda grid")
    require(isinstance(cfg["n_sets"], int) and cfg["n_sets"] > 0 and
            isinstance(cfg["sequences_per_set"], int) and cfg["sequences_per_set"] > 0,
            "Invalid training-set sizes")
    validate_trajectories(traces, seeds, cfg)
    validate_sources(run, meta, figure)
    if figure == 3:
        shape = (len(seeds), len(L), cfg["n_sets"])
        require(np.isfinite(cfg["residual_tol"]) and cfg["residual_tol"] > 0,
                "Invalid residual tolerance")
        check_statistics(data, (len(seeds), len(L)))
        require(data["weights"].shape == (*shape, 5), "Weight shape mismatch")
        for key in ("status", "residual_norm", "epochs", "per_set_rms",
                    "final_alpha", "backoffs", "last_update_norm"):
            require(data[key].shape == shape, f"Diagnostic shape mismatch: {key}")
        require(np.all(data["status"] == "converged"), "Nonconverged training sets")
        require(np.all(np.isfinite(data["residual_norm"])) and
                np.all(data["residual_norm"] >= 0) and
                np.all(data["residual_norm"] < cfg["residual_tol"]), "Residual check failed")
        require(np.all((data["epochs"] >= 0) & (data["epochs"] <= cfg["max_epochs"])),
                "Invalid iteration counts")
        rms = np.sqrt(np.mean((data["weights"] - np.arange(1, 6) / 6) ** 2, axis=-1))
        require(np.all(np.isfinite(rms)) and np.allclose(rms, data["per_set_rms"], atol=1e-12, rtol=1e-12)
                and np.allclose(rms.mean(axis=-1), data["Es"], atol=1e-12, rtol=1e-12),
                "RMS does not match saved weights")
    else:
        require(meta.get("figure") == 4, "Wrong experiment metadata")
        A = data["A"]
        require(np.array_equal(A, cfg["alpha_grid"]) and A.ndim == 1 and len(A) > 0
                and np.all(np.isfinite(A)) and np.all(A >= 0) and len(np.unique(A)) == len(A),
                "Invalid alpha grid")
        check_statistics(data, (len(seeds), len(L), len(A)))
        if summary.get("full_grid_requested"):
            require(summary.get("full_grid_complete") is True, "Incomplete full-grid supplement")
            full = arrays_from(run / "figure5_grid.npz")
            require(np.array_equal(full["seeds"], data["seeds"]) and np.array_equal(full["A"], A)
                    and np.allclose(full["L"], np.linspace(0, 1, 11), atol=1e-9, rtol=0),
                    "Full-grid coordinates or seeds disagree")
            check_statistics(full, (len(seeds), 11, len(A)))
            for i, lam in enumerate(L):
                match = np.flatnonzero(np.isclose(full["L"], lam, atol=1e-9, rtol=0))
                if len(match):
                    require(np.array_equal(full["Es"][:, match[0]], data["Es"][:, i]),
                            "Shared full-grid rows disagree")
    return data


def plot_module(figure):
    # Load only plotting code; legacy redraw never imports an experiment runner.
    path = ROOT / "src" / f"Figure_{figure}" / "plotting.py"
    spec = importlib.util.spec_from_file_location(f"artifact_plotting_{figure}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def redraw(figure, *, run=None, data_path=None, output=None, lambdas=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if run is not None:
        run = Path(run).resolve()
        data = validate_run(run, figure)
        source = run / "artifacts.npz"
        count = len(data.get("seeds", []))
    else:
        require(figure == 4, "Legacy NPZ redraw currently supports Figure 4 only")
        source = Path(data_path).resolve()
        data = arrays_from(source)
        if "Es" in data:
            count = len(data["Es"])
            data["E_mean"], data["E_std"] = data["Es"].mean(axis=0), data["Es"].std(axis=0)
        elif "E" in data:
            count = 1
            data["E_mean"], data["E_std"] = data["E"], np.zeros_like(data["E"])
        else:
            require("n_seeds" in data and "E_std" in data, "Legacy file lacks seed count or deviation")
            count = int(data["n_seeds"])
    module = plot_module(figure)
    figs = {}
    try:
        if figure == 3:
            require(np.all(np.diff(data["L"]) > 0) and np.isclose(data["L"][-1], 1),
                    "Figure 3 redraw requires sorted lambdas ending at 1")
            figs["figure3"] = module.plot_figure3(
                data["L"], data["E_mean"], data["E_std"], show_band=count > 1,
                title=f"Figure 3 - RMS at convergence ({count} seed(s))")
        elif figure == 5:
            figs = {"figure5": module.figure_from_arrays(data)}
        else:
            figs = module.figures_from_arrays(data, lambdas=lambdas, seed_count=count)
        parent = Path(output) if output else ROOT / "Records" / f"Figure_{figure}" / "plots"
        directory = parent / ("redraw_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
        directory.mkdir(parents=True, exist_ok=False)
        for name, fig in figs.items():
            fig.savefig(directory / f"{name}.png", dpi=150)
        shutil.copy2(ROOT / "src" / f"Figure_{figure}" / "plotting.py", directory / "plotting.py")
        manifest = dict(figure=figure, source=str(source), source_sha256=digest(source),
                        legacy=run is None, plot_lambdas=lambdas,
                        files=tree_hashes(directory))
        (directory / "redraw.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return directory
    finally:
        for fig in figs.values():
            plt.close(fig)


def promote(run, figure, *, results_root=None, plots=None):
    run = Path(run).resolve()
    data = validate_run(run, figure)
    require(run.name.startswith("run_"), "Expected an explicit run_ directory")
    require("seeds" in data and len(data["seeds"]) > 0,
            "Legacy data without verified seeds cannot be selected as a formal result")
    mode = "one_seed" if len(data["seeds"]) == 1 else "multi_seeds"
    root = Path(results_root).resolve() if results_root else ROOT / "src" / f"Figure_{figure}" / "results"
    parent = root / mode
    destination = parent / run.name
    require(destination == run or not destination.is_relative_to(run), "Destination is inside source run")
    original = tree_hashes(run)
    require(any(name.endswith(".png") and "/" not in name for name in original) or plots is not None,
            "No plots; redraw the run before promotion")
    presentation = None
    if plots is not None:
        plots = Path(plots).resolve()
        manifest = read_json(plots / "redraw.json")
        require(manifest["figure"] == figure and not manifest["legacy"]
                and manifest["source_sha256"] == digest(run / "artifacts.npz"),
                "Redraw does not belong to this run")
        for name, expected in manifest["files"].items():
            file = (plots / name).resolve()
            require(file.is_relative_to(plots) and digest(file) == expected, "Redraw hash mismatch")
        presentation = tree_hashes(plots)
        require("presentation" not in {Path(p).parts[0] for p in original},
                "Run already has a presentation directory")
    parent.mkdir(parents=True, exist_ok=True)
    if destination == run:
        require(plots is None, "Existing final runs are immutable; do not attach replacement plots in place")
        copied = original
    else:
        require(not destination.exists(), "Destination exists; refusing to overwrite a final run")
        with tempfile.TemporaryDirectory(prefix=".promote_", dir=parent) as temp:
            stage = Path(temp) / run.name
            shutil.copytree(run, stage)
            require(tree_hashes(stage) == original == tree_hashes(run), "Run changed during copy")
            if plots is not None:
                shutil.copytree(plots, stage / "presentation")
                require(tree_hashes(stage / "presentation") == presentation == tree_hashes(plots),
                        "Redraw changed during copy")
            copied = tree_hashes(stage)
            stage.rename(destination)
    # Each mode has its own index. Existing run files are never rewritten.
    index = {"figure": figure, "run": run.name, "seeds": data["seeds"].tolist(),
             "selected_utc": datetime.now(timezone.utc).isoformat(), "files": copied,
             "plots": "presentation" if plots is not None else "."}
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=parent,
                                     prefix=".final_", suffix=".json", delete=False) as handle:
        json.dump(index, handle, indent=2)
        temporary = Path(handle.name)
    try:
        temporary.replace(parent / "final.json")
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    draw = commands.add_parser("redraw", help="Plot saved data without training")
    draw.add_argument("--figure", type=int, choices=(3, 4, 5), required=True)
    source = draw.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path)
    source.add_argument("--data", type=Path, help="Legacy Figure 4 NPZ (redraw only)")
    draw.add_argument("--output-dir", type=Path)
    draw.add_argument("--plot-lambdas", type=float, nargs="+")
    select = commands.add_parser("promote", help="Copy a checked run and select it as final")
    select.add_argument("--figure", type=int, choices=(3, 4, 5), required=True)
    select.add_argument("--run-dir", type=Path, required=True)
    select.add_argument("--plots-dir", type=Path, help="Optional redraw to include as presentation/")
    args = parser.parse_args()
    if args.command == "redraw":
        output = redraw(args.figure, run=args.run_dir, data_path=args.data,
                        output=args.output_dir, lambdas=args.plot_lambdas)
    else:
        output = promote(args.run_dir, args.figure, plots=args.plots_dir)
    print(output)


if __name__ == "__main__":
    main()
