"""Figure 5 execution, explicit input selection and self-contained artifacts."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import numpy as np
import matplotlib.pyplot as plt

import experiment_artifacts as artifacts
from rltd.runlog import create_experiment_run, save_config_json, save_npz
from .experiment import load_config, make_training_sets, run_grid, derive_curve
from .plotting import figure_from_arrays

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_index(path):
    path = Path(path).resolve()
    index = artifacts.read_json(path)
    artifacts.require(index.get("figure") == 4, "Expected a Figure 4 final index")
    name = index["run"]
    artifacts.require(Path(name).name == name and name.startswith("run_"), "Invalid indexed run path")
    run = (path.parent / name).resolve()
    artifacts.require(run.is_relative_to(path.parent), "Indexed run escapes its parent")
    artifacts.require(bool(index.get("files")), "Final index has no artifact hashes")
    for relative, expected in index["files"].items():
        file = (run / relative).resolve()
        artifacts.require(file.is_relative_to(run) and artifacts.digest(file) == expected,
                          f"Final index hash mismatch: {relative}")
    data = artifacts.validate_run(run, 4)
    artifacts.require(data["seeds"].tolist() == index["seeds"], "Final index seed mismatch")
    return run


def figure4_input(run):
    run = Path(run).resolve()
    base = artifacts.validate_run(run, 4)
    summary = artifacts.read_json(run / "summary.json")
    if summary.get("full_grid_requested"):
        path = run / "figure5_grid.npz"
        data = artifacts.arrays_from(path)
    else:
        path, data = run / "artifacts.npz", base
    # Incomplete grids are errors; this path never invokes training.
    return path, derive_curve(data)


def normalized_config(cfg, data):
    result = dict(cfg)
    result.update(lambda_grid=data["L"].tolist(), alpha_grid=data["A"].tolist())
    if "seeds" in data:
        seeds = data["seeds"].tolist()
        result.update(seed=seeds[0], seeds=seeds, n_seeds=len(seeds))
    return result


def copy_inputs(source, target, names):
    hashes = {}
    for name in names:
        src = source / name
        if src.is_dir():
            shutil.copytree(src, target / name)
        else:
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target / name)
        for relative, expected in (artifacts.tree_hashes(src).items() if src.is_dir()
                                   else [("", artifacts.digest(src))]):
            key = (Path(name) / relative).as_posix()
            artifacts.require(artifacts.digest(target / key) == expected, "Input changed during copy")
            hashes[key] = expected
    return hashes


def finish(run, data, summary, *, no_show):
    save_npz(run, data)
    fig = figure_from_arrays(data)
    try:
        fig.savefig(run / "figure5.png", dpi=150)
        if not no_show:
            plt.show()
    finally:
        plt.close(fig)
    summary["complete"] = True
    save_config_json(run, summary, filename="summary.json")
    print(f"Results saved to {run}", flush=True)
    return run


def independent(cfg, *, multi=False, output=None, no_show=False):
    seeds = cfg["seeds"] if multi else [cfg["seed"]]
    mode = "one_seed" if len(seeds) == 1 else "multi_seeds"
    config = dict(cfg, seed=seeds[0], seeds=seeds, n_seeds=len(seeds))
    run = create_experiment_run(Path(output) if output else SCRIPT_DIR / "results" / mode,
                                config, seeds, 5)
    print(f"Output: {run}", flush=True)
    summary = dict(complete=False, requested_seeds=seeds, completed_seeds=[], kind="independent")
    save_config_json(run, {"kind": "independent"}, filename="source.json")
    save_config_json(run, summary, filename="summary.json")
    samples, traces = [], {}
    try:
        for seed in seeds:
            print(f"Running seed {seed}", flush=True)
            sets = make_training_sets(seed, config)
            L, A, E = run_grid(seed, config, training_sets=sets)
            samples.append(E)
            traces[str(seed)] = [[dict(states=s, outcome=int(z)) for s, z in batch] for batch in sets]
            summary["completed_seeds"].append(seed)
            Es = np.stack(samples)
            data = derive_curve(dict(L=L, A=A, Es=Es, seeds=np.array(summary["completed_seeds"]),
                                     E_mean=Es.mean(axis=0), E_std=Es.std(axis=0)))
            save_npz(run, data)
            save_config_json(run, traces, filename="training_sets.json")
            save_config_json(run, summary, filename="summary.json")
        # Persist the sorted grid that is actually stored in artifacts.npz.
        save_config_json(run, normalized_config(config, data))
        return finish(run, data, summary, no_show=no_show)
    except Exception as exc:
        summary.update(complete=False, error=str(exc))
        save_config_json(run, summary, filename="summary.json")
        raise


def from_saved(*, source_run=None, final_index=None, legacy_npz=None, output=None, no_show=False):
    if final_index is not None:
        source_run = resolve_index(final_index)
    if legacy_npz is not None:
        path = Path(legacy_npz).resolve()
        raw = artifacts.arrays_from(path)
        # Legacy compatibility exposes only an aggregate when identities are unknown.
        data = derive_curve(dict(L=raw["L"], A=raw["A"],
                                 E_mean=raw["E_mean"] if "E_mean" in raw else raw["E"]))
        seeds, mode = [], "legacy"
        cfg = dict(lambda_grid=data["L"].tolist(), alpha_grid=data["A"].tolist(),
                   seed=None, seeds=[], n_seeds=None,
                   declared_n_seeds=int(raw["n_seeds"]) if "n_seeds" in raw else None)
        lineage = dict(kind="legacy_npz", original_path=str(path), input_file="legacy.npz",
                       original_sha256=artifacts.digest(path))
    else:
        source_run = Path(source_run).resolve()
        path, data = figure4_input(source_run)
        seeds = data["seeds"].tolist()
        mode = "one_seed" if len(seeds) == 1 else "multi_seeds"
        cfg = normalized_config(artifacts.read_json(source_run / "config.json"), data)
        lineage = dict(kind="figure4_run", original_path=str(source_run), input_file=path.name,
                       original_sha256=artifacts.digest(path))
    run = create_experiment_run(Path(output) if output else SCRIPT_DIR / "results" / mode, cfg, seeds, 5)
    summary = dict(complete=False, requested_seeds=seeds, completed_seeds=seeds, kind=lineage["kind"])
    save_config_json(run, summary, filename="summary.json")
    try:
        if legacy_npz is not None:
            (run / "input").mkdir()
            shutil.copy2(path, run / "input" / "legacy.npz")
            lineage["files"] = artifacts.tree_hashes(run / "input")
        else:
            names = ["config.json", "metadata.json", "summary.json", "training_sets.json",
                     "artifacts.npz", "source"]
            if path.name == "figure5_grid.npz":
                names.append(path.name)
            lineage["files"] = copy_inputs(source_run, run / "input", names)
        artifacts.require(artifacts.digest(run / "input" / lineage["input_file"]) ==
                          lineage["original_sha256"], "Input changed while copying")
        save_config_json(run, lineage, filename="source.json")
        # Check the embedded copy too, so later validation does not need the source folder.
        embedded = (figure4_input(run / "input")[1] if legacy_npz is None else
                    derive_curve(dict(L=raw["L"], A=raw["A"],
                                      E_mean=raw["E_mean"] if "E_mean" in raw else raw["E"])))
        for key in data:
            artifacts.require(np.array_equal(data[key], embedded[key]), "Copied input disagrees with result")
        return finish(run, data, summary, no_show=no_show)
    except Exception as exc:
        summary.update(complete=False, error=str(exc))
        save_config_json(run, summary, filename="summary.json")
        raise


def validate_saved_run(run):
    run = Path(run).resolve()
    cfg, meta, summary, lineage = [artifacts.read_json(run / name)
                                   for name in ("config.json", "metadata.json", "summary.json", "source.json")]
    require = artifacts.require
    require(summary.get("complete") is True and meta.get("figure") == 5, "Incomplete or wrong Figure 5 run")
    require(summary["kind"] == lineage["kind"], "Source kind mismatch")
    artifacts.validate_sources(run, meta, 5)
    saved = artifacts.arrays_from(run / "artifacts.npz")
    expected = derive_curve(saved)
    require(np.array_equal(saved["L"], cfg["lambda_grid"]) and np.array_equal(saved["A"], cfg["alpha_grid"]),
            "Saved grid disagrees with config")
    for key, value in expected.items():
        require(key in saved and np.array_equal(saved[key], value), f"Figure 5 derived data mismatch: {key}")
    seeds = saved["seeds"].tolist() if "seeds" in saved else []
    require(seeds == meta["requested_seeds"] == summary["requested_seeds"] ==
            summary["completed_seeds"] == cfg["seeds"], "Seed lists disagree")
    if lineage["kind"] == "independent":
        require(bool(seeds), "Missing independent-run seeds")
        artifacts.validate_trajectories(artifacts.read_json(run / "training_sets.json"), seeds, cfg)
    else:
        require(bool(lineage.get("files")), "Missing input hashes")
        require(artifacts.tree_hashes(run / "input") == lineage["files"], "Embedded input hash mismatch")
        file = (run / "input" / lineage["input_file"]).resolve()
        require(file.is_relative_to(run / "input") and artifacts.digest(file) == lineage["original_sha256"],
                "Input identity mismatch")
        if lineage["kind"] == "figure4_run":
            upstream = figure4_input(run / "input")[1]
            input_cfg = normalized_config(artifacts.read_json(run / "input/config.json"), upstream)
            require(all(cfg[k] == input_cfg[k] for k in ("n_sets", "sequences_per_set", "w_init",
                                                        "seed", "seeds", "n_seeds")), "Source config mismatch")
        elif lineage["kind"] == "legacy_npz":
            require(not seeds, "Legacy seed identities must not be invented")
            raw = artifacts.arrays_from(file)
            upstream = derive_curve(dict(L=raw["L"], A=raw["A"],
                                         E_mean=raw["E_mean"] if "E_mean" in raw else raw["E"]))
        else:
            raise ValueError("Unknown Figure 5 source kind")
        for key, value in upstream.items():
            require(key in saved and np.array_equal(saved[key], value), f"Source result mismatch: {key}")
    return saved


def main(*, rapid=False, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-show", action="store_true")
    if rapid:
        source = parser.add_mutually_exclusive_group(required=True)
        source.add_argument("--run-dir", type=Path, help="Explicit Figure 4 run with a full grid")
        source.add_argument("--final-index", type=Path, help="Explicit Figure 4 final.json")
        source.add_argument("--legacy-npz", type=Path, help="Legacy aggregate; not eligible for formal promotion")
    else:
        parser.add_argument("--config", type=Path, default=SCRIPT_DIR / "config.json")
        parser.add_argument("--multi-seeds", action="store_true")
    args = parser.parse_args(argv)
    if rapid:
        from_saved(source_run=args.run_dir, final_index=args.final_index, legacy_npz=args.legacy_npz,
                   output=args.output_dir, no_show=args.no_show)
    else:
        independent(load_config(args.config), multi=args.multi_seeds,
                    output=args.output_dir, no_show=args.no_show)
