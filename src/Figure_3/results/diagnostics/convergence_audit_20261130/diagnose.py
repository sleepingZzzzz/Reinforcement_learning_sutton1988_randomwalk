"""Small paired diagnostic, not the full Figure 3 experiment."""
from pathlib import Path
import importlib.util
import json
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tests"))
import test_figure3 as checks
new = checks.figure3
spec = importlib.util.spec_from_file_location("figure3_before", OUT / "before/experiment.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

cfg = new.load_config(ROOT / "src/Figure_3/config.json")
lambdas = [0.0, 0.3, 0.8, 1.0]
seeds = [2, 7]
n_sets = 12
rows = []
traces = {}
started = time.perf_counter()
for seed in seeds:
    rng = np.random.default_rng(seed)
    sets = [new.make_training_set(rng, 10) for _ in range(n_sets)]
    traces[str(seed)] = [[{"states": states, "outcome": z} for states, z in s] for s in sets]
    for lam in lambdas:
        for index, training_set in enumerate(sets):
            w_old, epochs_old = old.train_to_convergence(
                training_set, alpha=cfg["alpha"], lam=lam,
                max_epochs=cfg["max_epochs"], tol=1e-6, w_init=cfg["w_init"],
            )
            result = new.train_to_convergence(
                training_set, alpha=cfg["alpha"], lam=lam,
                max_epochs=cfg["max_epochs"], residual_tol=cfg["residual_tol"],
                w_init=cfg["w_init"],
            )
            direct, rank, A, b = checks.fixed_point(training_set, lam)
            # Independent endpoint definitions, not the backward trace implementation.
            endpoint_gap = None
            if lam == 1:
                visits = np.zeros(5)
                outcomes = np.zeros(5)
                for states, z in training_set:
                    for s in states[:-1]:
                        visits[s - 1] += 1
                        outcomes[s - 1] += z
                endpoint = np.divide(outcomes, visits, out=np.full(5, 0.5), where=visits > 0)
                endpoint_gap = float(np.max(np.abs(direct - endpoint)))
            elif lam == 0:
                visits = np.zeros(5)
                transitions = np.zeros((5, 5))
                right = np.zeros(5)
                for states, z in training_set:
                    for s, following in zip(states[:-1], states[1:]):
                        visits[s - 1] += 1
                        if following == 6:
                            right[s - 1] += 1
                        elif following != 0:
                            transitions[s - 1, following - 1] += 1
                empirical_A = np.diag(visits) - transitions
                initial = np.full(5, 0.5)
                endpoint = initial + np.linalg.lstsq(
                    empirical_A, right - empirical_A @ initial, rcond=None
                )[0]
                endpoint_gap = float(np.max(np.abs(direct - endpoint)))
            rms = lambda w: float(np.sqrt(np.mean((w - np.arange(1, 6) / 6) ** 2)))
            rows.append({
                "seed": seed, "set": index, "lambda": lam, "rank": rank,
                "old_epochs": int(epochs_old), "new_epochs": result.epochs,
                "new_status": result.status, "new_final_alpha": result.final_alpha,
                "new_backoffs": result.backoffs,
                "old_residual": float(np.max(np.abs(b - A @ w_old))),
                "new_residual": result.residual_norm,
                "direct_residual": float(np.max(np.abs(b - A @ direct))),
                "old_weight_gap": float(np.max(np.abs(w_old - direct))),
                "new_weight_gap": float(np.max(np.abs(result.weights - direct))),
                "old_rms": rms(w_old), "new_rms": rms(result.weights), "direct_rms": rms(direct),
                "old_weights": w_old.tolist(), "new_weights": result.weights.tolist(),
                "direct_weights": direct.tolist(), "endpoint_gap": endpoint_gap,
            })
    print(f"finished paired diagnostic seed {seed}", flush=True)

summary_rows = []
for lam in lambdas:
    selected = [r for r in rows if r["lambda"] == lam]
    summary_rows.append({
        "lambda": lam,
        "old_mean_rms": float(np.mean([r["old_rms"] for r in selected])),
        "new_mean_rms": float(np.mean([r["new_rms"] for r in selected])),
        "direct_mean_rms": float(np.mean([r["direct_rms"] for r in selected])),
        "direct_pooled_rms": float(np.sqrt(np.mean([r["direct_rms"] ** 2 for r in selected]))),
        "max_new_residual": max(r["new_residual"] for r in selected),
    })

# Adversarial tiny-alpha example: same data and tol as discussed in the audit.
tiny_set = [([3, 4, 5, 6], 1)]
tiny_old, tiny_epochs = old.train_to_convergence(
    tiny_set, alpha=1e-9, lam=0, max_epochs=3, tol=1e-6, w_init=0.5
)
tiny_new = new.train_to_convergence(
    tiny_set, alpha=1e-9, lam=0, max_epochs=3, residual_tol=1e-6, w_init=0.5
)
tiny_A, tiny_b = checks.forward_fixed_point_system(tiny_set, 0)

summary = {
    "scope": {"seeds": seeds, "sets_per_seed": n_sets, "sequences_per_set": 10, "lambdas": lambdas},
    "paired_cases": len(rows), "all_new_converged": all(r["new_status"] == "converged" for r in rows),
    "max_old_new_rms_difference": max(abs(r["old_rms"] - r["new_rms"]) for r in rows),
    "max_old_direct_weight_gap": max(r["old_weight_gap"] for r in rows),
    "max_new_direct_weight_gap": max(r["new_weight_gap"] for r in rows),
    "max_endpoint_gap": max(r["endpoint_gap"] for r in rows if r["endpoint_gap"] is not None),
    "max_direct_residual": max(r["direct_residual"] for r in rows),
    "new_backoffs_total": sum(r["new_backoffs"] for r in rows),
    "rank_counts": {str(rank): sum(r["rank"] == rank for r in rows) for rank in sorted({r["rank"] for r in rows})},
    "by_lambda": summary_rows,
    "tiny_alpha": {
        "old_epochs": int(tiny_epochs),
        "old_residual": float(np.max(np.abs(tiny_b - tiny_A @ tiny_old))),
        "new_status": tiny_new.status, "new_epochs": tiny_new.epochs,
        "new_residual": tiny_new.residual_norm,
    },
    "elapsed_seconds": time.perf_counter() - started,
}
(OUT / "paired_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
(OUT / "training_sets.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")
(OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
