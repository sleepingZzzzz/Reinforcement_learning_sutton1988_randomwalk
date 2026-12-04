"""Bounded Figure 4 and artifact-workflow checks; no formal experiments."""
from pathlib import Path
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


f4 = load_module("figure4_experiment_test", ROOT / "src/Figure_4/experiment.py")
plots = load_module("figure4_plots_test", ROOT / "src/Figure_4/plotting.py")
import experiment_artifacts as artifacts


class Figure4Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = f4.load_config(ROOT / "src/Figure_4/config.json")
        self.cfg.update(n_sets=2, sequences_per_set=3, n_seeds=2,
                        seeds=[0, 1], alpha_grid=np.array([0., .1]),
                        lambda_grid=np.array([0., .3, .8, 1.]))

    def tearDown(self):
        plt.close("all")

    def test_protocol_matches_independent_forward_returns(self):
        sets = f4.make_training_sets(2, self.cfg)
        L, A, E = f4.run_figure4_grid(2, self.cfg, training_sets=sets)
        expected = np.empty_like(E)
        for i, lam in enumerate(L):
            for j, alpha in enumerate(A):
                errs = []
                for episodes in sets:
                    w = np.full(5, .5)
                    for states, z in episodes:
                        dw = np.zeros(5)
                        T = len(states) - 1
                        for t, s in enumerate(states[:-1]):
                            target = sum((1-lam) * lam**(k-t-1) * w[states[k]-1]
                                         for k in range(t+1, T))
                            target += lam**(T-t-1) * z
                            dw[s-1] += alpha * (target - w[s-1])
                        w += dw
                    errs.append(np.sqrt(np.mean((w - np.arange(1, 6)/6)**2)))
                expected[i, j] = np.mean(errs)
        np.testing.assert_allclose(E, expected, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(E[:, 0], np.sqrt(1/18), atol=1e-14)

    def test_original_grid_numbers_are_unchanged(self):
        # Verified against the pre-change implementation at 467829a88d3b.
        expected = np.array([
            [0.23570226039551584, 0.19544536036675028],
            [0.23570226039551584, 0.1885437941181921],
            [0.23570226039551584, 0.16629669940826547],
            [0.23570226039551584, 0.14930370212160798],
        ])
        np.testing.assert_allclose(f4.run_figure4_grid(2, self.cfg)[2], expected,
                                   atol=1e-14, rtol=1e-14)

    def test_unsorted_full_grid_reorders_without_training(self):
        L = np.linspace(0, 1, 11)[::-1]
        A = np.array([.1, 0])
        Es = np.arange(44.).reshape(2, 11, 2)
        with patch.object(f4, "run_figure4_grid", side_effect=AssertionError("Unexpected training")):
            full, mean = f4.compute_full_lambda_grid([0, 1], self.cfg, L, A, Es.mean(axis=0))
            _, samples = f4.compute_full_lambda_samples([0, 1], self.cfg, L, A, Es)
        np.testing.assert_array_equal(full, np.linspace(0, 1, 11))
        np.testing.assert_array_equal(mean, Es.mean(axis=0)[::-1])
        np.testing.assert_array_equal(samples, Es[:, ::-1])

    def test_supplement_only_computes_missing_rows(self):
        seeds = [0, 1]
        L, A, _ = f4.run_figure4_grid(0, self.cfg)
        Es = np.stack([f4.run_figure4_grid(s, self.cfg)[2] for s in seeds])
        with patch.object(f4, "run_figure4_grid", wraps=f4.run_figure4_grid) as run:
            full, completed = f4.compute_full_lambda_samples(seeds, self.cfg, L, A, Es)
        self.assertEqual(run.call_count, 2)
        self.assertTrue(all(len(call.args[1]["lambda_grid"]) == 7 for call in run.call_args_list))
        fullcfg = dict(self.cfg, lambda_grid=full)
        for i, seed in enumerate(seeds):
            np.testing.assert_array_equal(completed[i], f4.run_figure4_grid(seed, fullcfg)[2])

    def test_heatmap_nonuniform_coordinates_and_values(self):
        L, A = np.array([1., 0., .3]), np.array([.2, 0.])
        E = np.array([[10., 11.], [20., 21.], [30., 31.]])
        fig = plots.plot_error_heatmap(L, A, E)
        mesh = fig.axes[0].collections[0]
        coords = mesh.get_coordinates()
        np.testing.assert_allclose(coords[:, 0, 1], [-.15, .15, .65, 1.35])
        np.testing.assert_array_equal(np.asarray(mesh.get_array()).reshape(3, 2),
                                      E[np.ix_([1, 2, 0], [1, 0])])

    def test_missing_lambda_rejected_and_curves_sorted(self):
        L, A, E = f4.run_figure4_grid(2, self.cfg)
        with self.assertRaisesRegex(ValueError, "absent"):
            plots.plot_figure4_curves(L, A, E, lambdas_to_plot=[.7])
        fig = plots.plot_figure4_curves(L, A[::-1], E[:, ::-1])
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_xdata(), A)
        with self.assertRaises(ValueError):
            plots.plot_error_heatmap([0, 0], A, E[:2])

    def test_cli_redraw_promotion_and_rejection(self):
        with tempfile.TemporaryDirectory(prefix=".figure4_test_", dir=ROOT) as temp:
            parent = Path(temp)
            cfg = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in self.cfg.items()}
            config = parent / "config.json"
            config.write_text(json.dumps(cfg), encoding="utf-8")
            env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(parent / "mpl"))
            runs = []
            for script in ("Figure_4.py", "Figure_4_seeds.py"):
                output = parent / script.removesuffix(".py")
                result = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "src/Figure_4" / script),
                     "--config", str(config), "--output-dir", str(output), "--no-show"],
                    cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(result.stdout.count("Running seed"), 1 if script == "Figure_4.py" else 2)
                run = next(output.iterdir())
                data = artifacts.validate_run(run, 4)
                self.assertEqual(len(data["seeds"]), 1 if script == "Figure_4.py" else 2)
                runs.append(run)
            source_hashes = artifacts.tree_hashes(runs[0])
            redraw = artifacts.redraw(4, run=runs[0], output=parent / "plots")
            self.assertEqual(artifacts.tree_hashes(runs[0]), source_hashes)
            results = parent / "results"
            dest = artifacts.promote(runs[0], 4, results_root=results, plots=redraw)
            for name, value in source_hashes.items():
                self.assertEqual(artifacts.digest(dest / name), value)
            index = artifacts.read_json(results / "one_seed/final.json")
            self.assertEqual(index["run"], runs[0].name)
            self.assertEqual(index["plots"], "presentation")
            with self.assertRaisesRegex(ValueError, "exists"):
                artifacts.promote(runs[0], 4, results_root=results)
            multi = artifacts.promote(runs[1], 4, results_root=results)
            self.assertTrue((results / "multi_seeds/final.json").exists())
            self.assertEqual(artifacts.read_json(results / "one_seed/final.json"), index)
            self.assertEqual(artifacts.tree_hashes(runs[1]), artifacts.tree_hashes(multi))
            # Selecting an already-final run changes only its external index.
            artifacts.promote(multi, 4, results_root=results)
            self.assertEqual(artifacts.tree_hashes(runs[1]), artifacts.tree_hashes(multi))
            summary_path = runs[0] / "summary.json"
            summary = artifacts.read_json(summary_path)
            summary["complete"] = False
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                artifacts.promote(runs[0], 4, results_root=parent / "rejected")
            self.assertFalse((parent / "rejected").exists())
            summary["complete"] = True
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            broken = artifacts.arrays_from(runs[0] / "artifacts.npz")
            broken["E_mean"][0, 0] += 1
            np.savez(runs[0] / "artifacts.npz", **broken)
            with self.assertRaisesRegex(ValueError, "Mean"):
                artifacts.validate_run(runs[0], 4)

    def test_existing_final_figure3_is_readable(self):
        run = ROOT / "src/Figure_3/results/one_seed/run_20261130T135243_826660Z"
        if not (run / "artifacts.npz").exists():
            self.skipTest("Historical local run is not installed")
        data = artifacts.validate_run(run, 3)
        self.assertEqual(data["seeds"].tolist(), [2])


if __name__ == "__main__":
    unittest.main()
