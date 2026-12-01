"""Focused Figure 3 checks; no full single-seed experiment is executed."""

from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "src" / "Figure_3"
sys.path.insert(0, str(FIGURE_DIR))
import experiment as figure3  # noqa: E402


def forward_fixed_point_system(training_set, lam):
    """Build A w = b independently from forward lambda-returns.

    For each occurrence x_t, target = (1-lambda) sum_{k>t}
    lambda**(k-t-1) P_k + lambda**(T-t-1) z. No backward traces.
    """
    A = np.zeros((5, 5))
    b = np.zeros(5)
    for states, z in training_set:
        X = np.eye(5)[np.asarray(states[:-1]) - 1]
        T = len(X)
        for t, x in enumerate(X):
            future = np.zeros(5)
            for k in range(t + 1, T):
                future += (1 - lam) * lam ** (k - t - 1) * X[k]
            A += np.outer(x, x - future)
            b += x * lam ** (T - t - 1) * z
    return A, b


def fixed_point(training_set, lam, w_init=0.5):
    A, b = forward_fixed_point_system(training_set, lam)
    initial = np.full(5, w_init)
    correction, _, rank, _ = np.linalg.lstsq(A, b - A @ initial, rcond=None)
    w = initial + correction
    if np.max(np.abs(A @ w - b)) > 1e-10:
        raise ValueError("Inconsistent fixed-point equations")
    return w, int(rank), A, b


class Figure3Tests(unittest.TestCase):
    def setUp(self):
        self.training_set = [
            ([3, 2, 3, 4, 5, 6], 1),
            ([3, 4, 3, 2, 1, 0], 0),
            ([3, 4, 5, 4, 3, 2, 1, 0], 0),
        ]
        self.kwargs = dict(alpha=0.03, lam=0.3, max_epochs=10000, residual_tol=1e-6, w_init=0.5)

    def test_hand_calculated_short_episode(self):
        g = figure3.training_set_update(np.full(5, 0.5), [([3, 4, 5, 6], 1)], 0.5)
        np.testing.assert_array_equal(g, [0, 0, 0.125, 0.25, 0.5])

    def test_repeated_state_accumulates_and_left_terminal(self):
        w = np.full(5, 0.5)
        np.testing.assert_array_equal(
            figure3.training_set_update(w, [([3, 2, 3, 4, 5, 6], 1)], 1),
            [0, 0.5, 1, 0.5, 0.5],
        )
        np.testing.assert_array_equal(
            figure3.training_set_update(w, [([3, 2, 1, 0], 0)], 1),
            [-0.5, -0.5, -0.5, 0, 0],
        )

    def test_forward_and_backward_updates_match(self):
        w = np.array([0.13, 0.29, 0.47, 0.68, 0.84])
        for lam in [0, 0.3, 0.8, 1]:
            A, b = forward_fixed_point_system(self.training_set, lam)
            np.testing.assert_allclose(
                figure3.training_set_update(w, self.training_set, lam),
                b - A @ w, atol=1e-14, rtol=1e-14,
            )

    def test_td1_matches_visit_weighted_supervised_solution(self):
        weighted_outcomes = np.zeros(5)
        visits = np.zeros(5)
        for states, z in self.training_set:
            for s in states[:-1]:
                weighted_outcomes[s - 1] += z
                visits[s - 1] += 1
        expected = np.divide(weighted_outcomes, visits, out=np.full(5, 0.5), where=visits > 0)
        actual, _, _, _ = fixed_point(self.training_set, 1)
        np.testing.assert_allclose(actual, expected, atol=1e-14)

    def test_iterative_weights_match_independent_fixed_points(self):
        for lam in [0, 0.3, 0.8, 1]:
            result = figure3.train_to_convergence(self.training_set, **(self.kwargs | {"lam": lam}))
            expected, _, A, b = fixed_point(self.training_set, lam)
            self.assertEqual(result.status, "converged")
            self.assertLess(result.residual_norm, self.kwargs["residual_tol"])
            np.testing.assert_allclose(result.weights, expected, atol=3e-6, rtol=0)
            self.assertAlmostEqual(result.residual_norm, np.max(np.abs(b - A @ result.weights)), places=13)

    def test_tiny_alpha_does_not_claim_convergence(self):
        result = figure3.train_to_convergence(
            [([3, 4, 5, 6], 1)],
            **(self.kwargs | {"alpha": 1e-9, "lam": 0, "max_epochs": 3}),
        )
        self.assertEqual(result.status, "max_epochs")
        self.assertEqual(result.epochs, 3)
        self.assertGreater(result.residual_norm, 0.49)
        self.assertLess(result.last_update_norm, 1e-6)

    def test_cap_is_explicit_and_residual_matches_returned_weights(self):
        result = figure3.train_to_convergence(self.training_set, **(self.kwargs | {"max_epochs": 1}))
        self.assertEqual(result.status, "max_epochs")
        expected = figure3.training_set_update(result.weights, self.training_set, 0.3)
        self.assertEqual(result.residual_norm, np.max(np.abs(expected)))

    def test_zero_epoch_budget_and_unvisited_states(self):
        data = [([3, 4, 5, 6], 1)]
        result = figure3.train_to_convergence(data, **(self.kwargs | {"max_epochs": 0}))
        self.assertEqual(result.status, "max_epochs")
        self.assertEqual(result.epochs, 0)
        expected, rank, _, _ = fixed_point(data, 0)
        self.assertEqual(rank, 3)
        np.testing.assert_allclose(expected, [0.5, 0.5, 1, 1, 1], atol=1e-14)

    def test_overflow_has_explicit_status(self):
        data = [([3, 4, 5, 6], 1)] * 4
        result = figure3.train_to_convergence(
            data, **(self.kwargs | {"alpha": np.finfo(float).max, "lam": 1})
        )
        self.assertEqual(result.status, "numerical_error")

    def test_backoff_is_recorded(self):
        result = figure3.train_to_convergence(self.training_set, **(self.kwargs | {"alpha": 3.0}))
        self.assertGreater(result.backoffs, 0)
        self.assertLess(result.final_alpha, 3.0)
        self.assertEqual(result.status, "converged")

    def test_invalid_inputs_are_rejected(self):
        for change in [{"alpha": 0}, {"residual_tol": 0}, {"lam": 2}, {"w_init": np.nan}]:
            with self.assertRaises(ValueError):
                figure3.train_to_convergence(self.training_set, **(self.kwargs | change))
        with self.assertRaises(ValueError):
            figure3.train_to_convergence([([3, 4, 5, 6], 0)], **self.kwargs)

    def test_incomplete_run_is_saved_without_success_average(self):
        cfg = figure3.load_config(FIGURE_DIR / "config.json")
        cfg.update(n_sets=2, max_epochs=0, lambda_grid=np.array([0.0, 1.0]))
        result = figure3.run_figure3(2, cfg)
        self.assertFalse(result.complete)
        self.assertTrue(np.isnan(result.E).all())
        self.assertTrue(np.isfinite(result.per_set_rms).all())
        with tempfile.TemporaryDirectory(prefix=".figure3_test_", dir=ROOT) as tmp:
            run = figure3.create_run_directory(Path(tmp), cfg, [2])
            figure3.save_run_results(run, [result], [2])
            with np.load(run / "artifacts.npz", allow_pickle=False) as data:
                self.assertEqual(data["weights"].shape, (1, 2, 2, 5))
                np.testing.assert_array_equal(data["status"], result.status[None])
                self.assertTrue(np.isnan(data["E_mean"]).all())
            summary = json.loads((run / "summary.json").read_text())
            self.assertFalse(summary["complete"])
            self.assertEqual(summary["status_counts"], {"max_epochs": 4})
            self.assertEqual(len(json.loads((run / "training_sets.json").read_text())["2"]), 2)
            second = figure3.create_run_directory(Path(tmp), cfg, [2])
            self.assertNotEqual(run, second)

    def test_both_entrypoints_on_small_configs_and_failure(self):
        with tempfile.TemporaryDirectory(prefix=".figure3_test_", dir=ROOT) as tmp:
            parent = Path(tmp)
            cfg = json.loads((FIGURE_DIR / "config.json").read_text())
            cfg.update(n_sets=2, n_seeds=2, lambda_grid=[0.0, 1.0])
            config = parent / "config.json"
            config.write_text(json.dumps(cfg), encoding="utf-8")
            env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(parent / "mpl"), PYTHONIOENCODING="utf-8")
            for name in ["Figure_3.py", "Figure_3_seeds.py"]:
                output = parent / name.removesuffix(".py")
                completed = subprocess.run(
                    [sys.executable, "-B", str(FIGURE_DIR / name), "--config", str(config),
                     "--output-dir", str(output), "--no-show"],
                    env=env, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=60,
                )
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                run = next(output.iterdir())
                self.assertTrue(json.loads((run / "summary.json").read_text())["complete"])
                self.assertTrue(list(run.glob("*.png")))
            cfg["max_epochs"] = 0
            config.write_text(json.dumps(cfg), encoding="utf-8")
            output = parent / "failed"
            failed = subprocess.run(
                [sys.executable, "-B", str(FIGURE_DIR / "Figure_3.py"), "--config", str(config),
                 "--output-dir", str(output), "--no-show"],
                env=env, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=60,
            )
            self.assertNotEqual(failed.returncode, 0)
            run = next(output.iterdir())
            self.assertTrue((run / "artifacts.npz").exists())
            self.assertFalse(list(run.glob("*.png")))


if __name__ == "__main__":
    unittest.main()
