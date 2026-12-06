"""Small Figure 5 protocol and artifact tests; no formal experiments."""
from pathlib import Path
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import experiment_artifacts as art
from Figure_4 import experiment as f4
from Figure_5 import experiment as f5
from Figure_5 import runner


class Figure5Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = f5.load_config(ROOT / "src/Figure_5/config.json")
        self.cfg.update(n_sets=2, sequences_per_set=2, n_seeds=2, seeds=[0, 1],
                        alpha_grid=np.array([0., .1]))

    def test_permutations_and_exact_ties(self):
        L, A = np.array([1., 0., .3]), np.array([.2, .1, 0.])
        E = np.array([[.2, .1, .1], [.4, .3, .1], [.1, .1, .3]])
        out = f5.derive_curve(dict(L=L, A=A, E_mean=E), full_grid=False)
        np.testing.assert_array_equal(out["L"], [0., .3, 1.])
        np.testing.assert_array_equal(out["best_alpha"], [0., .1, 0.])
        np.testing.assert_array_equal(out["tie_mask"], [[True, False, False],
                                                       [False, True, True], [True, True, False]])
        L2, best, errors = f5.best_alpha_curve(L, A, E)
        np.testing.assert_array_equal(best, out["best_alpha"])
        np.testing.assert_array_equal(errors, [.1, .1, .1])

    def test_mean_before_minimum_and_common_alpha_variation(self):
        samples = np.tile(np.array([[[0., 10.]], [[8., 0.]]]), (1, 11, 1))
        out = f5.derive_curve(dict(L=np.linspace(0, 1, 11), A=[.1, .2],
                                   Es=samples, seeds=np.array([3, 7]), E_mean=samples.mean(axis=0)))
        np.testing.assert_array_equal(out["best_error"], np.full(11, 4.))
        np.testing.assert_array_equal(out["selected_seed_std"], np.full(11, 4.))
        np.testing.assert_array_equal(out["selected_seed_errors"], samples[:, :, 0])
        self.assertEqual(float(samples.min(axis=2).mean()), 0.)
        self.assertTrue(np.all(out["best_alpha"] == .1))

    def test_reject_bad_grids_and_statistics(self):
        L, A, E = np.linspace(0, 1, 11), np.array([0., .1]), np.ones((11, 2))
        cases = [(L[:-1], A, E[:-1]), (np.r_[L[:-1], .9], A, E),
                 (L, [0., 0.], E), (L, A, E[:, :1]), (L, A, E * np.nan),
                 (L, A, E * np.inf), (L, A, -E)]
        for grid, alpha, error in cases:
            with self.assertRaises(ValueError):
                f5.derive_curve(dict(L=grid, A=alpha, E_mean=error))
        with self.assertRaisesRegex(ValueError, "Mean"):
            f5.derive_curve(dict(L=L, A=A, E_mean=E, Es=np.zeros((1, 11, 2)), seeds=[2]))

    def test_supplement_reuses_supplied_trajectories(self):
        cfg = dict(self.cfg, lambda_grid=np.array([0., 1.]))
        sets = f4.make_training_sets(17, cfg)  # Intentionally different from seed 2.
        L, A, E = f4.run_figure4_grid(2, cfg, training_sets=sets)
        with patch.object(f4, "make_training_sets", side_effect=AssertionError("Regenerated trajectories")):
            full, samples = f4.compute_full_lambda_samples(
                [2], cfg, L, A, E[None], training_sets_by_seed={2: sets})
            direct = f4.run_figure4_grid(2, dict(cfg, lambda_grid=full), training_sets=sets)[2]
        np.testing.assert_array_equal(samples[0], direct)
        np.testing.assert_array_equal(samples[0, [0, 10]], E)

    def cli(self, script, args, parent):
        env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(parent / "mpl"))
        result = subprocess.run([sys.executable, "-B", str(ROOT / script), *args],
                                cwd=ROOT, env=env, capture_output=True, text=True,
                                encoding="utf-8", timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_single_cli_full_grid_rapid_index_and_redraw(self):
        with tempfile.TemporaryDirectory(prefix=".figure5_test_", dir=ROOT) as temp:
            parent = Path(temp)
            cfg = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in self.cfg.items()}
            config4 = parent / "f4.json"
            config4.write_text(json.dumps(dict(cfg, lambda_grid=[0., .3, .8, 1.])), encoding="utf-8")
            config5 = parent / "f5.json"
            config5.write_text(json.dumps(cfg), encoding="utf-8")
            self.cli("src/Figure_4/Figure_4.py", ["--config", str(config4), "--full-grid",
                     "--output-dir", str(parent / "f4"), "--no-show"], parent)
            source = next((parent / "f4").iterdir())
            self.assertTrue(art.read_json(source / "summary.json")["full_grid_complete"])
            before = art.tree_hashes(source)
            self.cli("src/Figure_5/Figure_5.py", ["--config", str(config5),
                     "--output-dir", str(parent / "independent"), "--no-show"], parent)
            independent = next((parent / "independent").iterdir())
            self.cli("src/Figure_5/Figure_5_rapid.py", ["--run-dir", str(source),
                     "--output-dir", str(parent / "rapid"), "--no-show"], parent)
            rapid = next((parent / "rapid").iterdir())
            one = art.validate_run(independent, 5)
            two = art.validate_run(rapid, 5)
            for name in one:
                if np.issubdtype(one[name].dtype, np.floating):
                    np.testing.assert_allclose(one[name], two[name], atol=1e-14, rtol=1e-14)
                else:
                    np.testing.assert_array_equal(one[name], two[name])
            dest4 = art.promote(source, 4, results_root=parent / "final4")
            with patch.object(runner, "run_grid", side_effect=AssertionError("Rapid trained")), patch.object(
                    f4, "run_figure4_grid", side_effect=AssertionError("Rapid trained")):
                indexed = runner.from_saved(final_index=dest4.parent / "final.json",
                                            output=parent / "indexed", no_show=True)
                redraw = art.redraw(5, run=indexed, output=parent / "redraw")
            copied = art.promote(rapid, 5, results_root=parent / "final5", plots=redraw)
            self.assertTrue((copied / "presentation/figure5.png").exists())
            self.assertEqual(before, art.tree_hashes(source))
            # Derived runs remain verifiable after the external source is relocated.
            source.rename(parent / "moved_source")
            art.validate_run(rapid, 5)
            wrong = art.read_json(dest4.parent / "final.json")
            wrong["files"]["artifacts.npz"] = "0" * 64
            (dest4.parent / "final.json").write_text(json.dumps(wrong), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                runner.resolve_index(dest4.parent / "final.json")
            bad = art.arrays_from(rapid / "artifacts.npz")
            bad["best_error"][0] += .01
            np.savez(rapid / "artifacts.npz", **bad)
            with self.assertRaisesRegex(ValueError, "derived data mismatch"):
                art.validate_run(rapid, 5)

    def test_multi_seed_independent_legacy_and_failure(self):
        with tempfile.TemporaryDirectory(prefix=".figure5_test_", dir=ROOT) as temp:
            parent = Path(temp)
            run = runner.independent(self.cfg, multi=True, output=parent / "multi", no_show=True)
            data = art.validate_run(run, 5)
            self.assertEqual(data["Es"].shape, (2, 11, 2))
            promoted = art.promote(run, 5, results_root=parent / "final")
            self.assertEqual(promoted.parent.name, "multi_seeds")
            legacy = parent / "legacy.npz"
            np.savez(legacy, L=data["L"][::-1], A=data["A"][::-1],
                     E_mean=data["E_mean"][::-1, ::-1], n_seeds=2)
            with patch.object(runner, "run_grid", side_effect=AssertionError("Legacy trained")):
                derived = runner.from_saved(legacy_npz=legacy, output=parent / "legacy", no_show=True)
            checked = art.validate_run(derived, 5)
            self.assertNotIn("seeds", checked)
            self.assertNotIn("Es", checked)
            np.testing.assert_array_equal(checked["best_error"], data["best_error"])
            with self.assertRaisesRegex(ValueError, "Legacy"):
                art.promote(derived, 5, results_root=parent / "rejected")
            summary = art.read_json(run / "summary.json")
            summary["complete"] = False
            (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                art.validate_run(run, 5)

    def test_rapid_requires_explicit_input(self):
        with self.assertRaises(SystemExit):
            runner.main(rapid=True, argv=["--no-show"])


if __name__ == "__main__":
    unittest.main()
