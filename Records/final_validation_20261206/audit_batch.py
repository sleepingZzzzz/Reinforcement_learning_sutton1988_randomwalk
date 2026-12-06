"""Independent forward-return audit of the approved saved experiment batch."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
import experiment_artifacts as artifacts


def episode_operator(episode, lambdas):
    # G_t(lambda) = (1-lambda)*V(s_{t+1}) + lambda*G_{t+1}(lambda).
    # Express each forward return as affine coefficients of frozen weights.
    states = episode['states']
    coefficient = np.zeros((len(lambdas), 5))
    constant = np.full(len(lambdas), episode['outcome'], dtype=float)
    matrix = np.zeros((len(lambdas), 5, 5))
    bias = np.zeros((len(lambdas), 5))
    for t in range(len(states) - 2, -1, -1):
        current, following = states[t] - 1, states[t + 1]
        if following not in (0, 6):
            coefficient *= lambdas[:, None]
            coefficient[:, following - 1] += 1 - lambdas
            constant *= lambdas
        matrix[:, current, :] += coefficient
        matrix[:, current, current] -= 1
        bias[:, current] += constant
    return matrix, bias


def check_preserved():
    manifests = [HERE / 'baseline_hashes.json', ROOT /
        'src/Figure_3/results/diagnostics/convergence_audit_20261130/historical_hashes.json']
    counts = []
    for manifest in manifests:
        hashes = artifacts.read_json(manifest)
        checked = 0
        for name, digest in hashes.items():
            if name.endswith('/final.json'):
                continue  # Only selection indexes may intentionally change.
            artifacts.require(artifacts.digest(ROOT / name) == digest, f'Historical file changed: {name}')
            checked += 1
        counts.append(checked)
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--promote', action='store_true')
    args = parser.parse_args()
    batch = artifacts.read_json(HERE / 'batch.json')
    artifacts.require(batch['status'] == 'computed_and_structurally_validated', 'Batch is not complete')
    runs = {k: ROOT / v for k, v in batch['paths'].items()}
    values = {k: artifacts.validate_run(v, int(k[6])) for k, v in runs.items()}
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(), status='auditing',
                  runs=batch['paths'], tests=batch['tests'], limitations=[
        'Numerical agreement with the corrected original Figure 3 remains unresolved.',
        'Figure 5 chooses alpha on the same finite grid and data used for evaluation.',
        'Seed standard deviations are descriptive variability, not confidence intervals.',
        'Single-seed Figure 3 and Figure 4 runs were reused after source and artifact checks.',
    ])
    report['preserved_file_counts'] = check_preserved()
    for figure in (3, 4):
        single, multi = values[f'figure{figure}_single'], values[f'figure{figure}_multi']
        artifacts.require(multi['seeds'].tolist() == list(range(100)), 'Expected seeds 0 through 99')
        for key in (('Es', 'weights', 'status', 'epochs', 'residual_norm') if figure == 3 else ('Es',)):
            artifacts.require(np.array_equal(single[key][0], multi[key][2]),
                              f'Single/multi seed 2 mismatch: Figure {figure} {key}')
    traces3 = artifacts.read_json(runs['figure3_multi'] / 'training_sets.json')
    traces4 = artifacts.read_json(runs['figure4_multi'] / 'training_sets.json')
    artifacts.require(traces3 == traces4, 'Figure 3 and Figure 4 trajectories differ')
    for figure in (3, 4):
        single = artifacts.read_json(runs[f'figure{figure}_single'] / 'training_sets.json')
        artifacts.require(single['2'] == traces4['2'], 'Single/multi trajectories differ')
    full = artifacts.arrays_from(runs['figure4_multi'] / 'figure5_grid.npz')
    full_single = artifacts.arrays_from(runs['figure4_single'] / 'figure5_grid.npz')
    artifacts.require(np.array_equal(full_single['Es'][0], full['Es'][2]), 'Full-grid seed 2 mismatch')
    lambdas, alphas = full['L'], full['A']
    cfg = artifacts.read_json(runs['figure4_multi'] / 'config.json')
    cfg3 = artifacts.read_json(runs['figure3_multi'] / 'config.json')
    f3 = values['figure3_multi']
    recalculated = np.empty_like(full['Es'])
    residuals = np.empty_like(f3['residual_norm'])
    monte_carlo_max_difference = 0.0
    start = time.perf_counter()
    for seed in range(100):
        errors = []
        for set_index, training_set in enumerate(traces4[str(seed)]):
            w = np.full((len(lambdas), len(alphas), 5), cfg['w_init'])
            matrix_sum = np.zeros((len(lambdas), 5, 5))
            bias_sum = np.zeros((len(lambdas), 5))
            visits, outcomes = np.zeros(5), np.zeros(5)
            for episode in training_set:
                matrix, bias = episode_operator(episode, lambdas)
                w += alphas[None, :, None] * (np.einsum('lij,laj->lai', matrix, w) + bias[:, None, :])
                matrix_sum += matrix
                bias_sum += bias
                for state in episode['states'][:-1]:
                    visits[state - 1] += 1
                    outcomes[state - 1] += episode['outcome']
            errors.append(np.sqrt(np.mean((w - np.arange(1, 6) / 6)**2, axis=-1)))
            residual = np.einsum('lij,lj->li', matrix_sum, f3['weights'][seed, :, set_index]) + bias_sum
            residuals[seed, :, set_index] = np.max(np.abs(residual), axis=-1)
            mc = np.divide(outcomes, visits, out=np.full(5, cfg3['w_init']), where=visits > 0)
            monte_carlo_max_difference = max(monte_carlo_max_difference,
                float(np.max(np.abs(mc - f3['weights'][seed, -1, set_index]))))
        recalculated[seed] = np.mean(errors, axis=0)
        if seed % 10 == 9:
            print(f'Independent forward-return audit: {seed + 1}/100 seeds', flush=True)
    np.savez_compressed(HERE / 'independent_audit_arrays.npz', L=lambdas, A=alphas,
                        figure4_Es=recalculated, figure3_residuals=residuals)
    artifacts.require(np.allclose(recalculated, full['Es'], atol=1e-11, rtol=1e-11),
                      'Independent Figure 4 grid replay disagrees')
    artifacts.require(np.all(residuals < cfg3['residual_tol']), 'Independent residual exceeds tolerance')
    artifacts.require(np.allclose(residuals, f3['residual_norm'], atol=1e-12, rtol=1e-7),
                      'Saved residual does not agree with independent forward returns')
    artifacts.require(monte_carlo_max_difference < 1e-6, 'Lambda=1 supervised fixed point mismatch')
    artifacts.require(np.allclose(full['Es'][:, :, 0], np.sqrt(1 / 18), atol=1e-14, rtol=0),
                      'Alpha=0 must retain initialization RMS')
    report['independent_validation'] = dict(seeds=100, sets_per_seed=100, episodes_per_set=10,
        figure4_grid_shape=list(full['Es'].shape), figure4_max_abs_difference=float(np.max(np.abs(recalculated-full['Es']))),
        figure3_checked_residuals=int(residuals.size), figure3_max_residual=float(residuals.max()),
        figure3_residual_max_abs_difference=float(np.max(np.abs(residuals-f3['residual_norm']))),
        lambda1_supervised_max_weight_difference=monte_carlo_max_difference,
        seconds=time.perf_counter()-start, single_multi_seed2_equal=True, shared_trajectories_equal=True)
    report['results'] = {}
    for mode in ('single', 'multi'):
        d3, d4, d5 = [values[f'figure{f}_{mode}'] for f in (3, 4, 5)]
        mean = d5['Es'].mean(axis=0)
        index = np.argmin(mean, axis=1)
        expected = mean[np.arange(len(mean)), index]
        # Reordered array strides can change floating-point summation by a few ulps.
        artifacts.require(np.allclose(expected, d5['best_error'], atol=1e-12, rtol=1e-12),
                          'Figure 5 mean-then-min mismatch')
        artifacts.require(np.array_equal(d5['A'][index], d5['best_alpha']), 'Figure 5 selected alpha mismatch')
        best = int(np.argmin(expected))
        report['results'][mode] = dict(seeds=d3['seeds'].tolist(), figure3_mean=d3['E_mean'].tolist(),
            figure3_std=d3['E_std'].tolist(), figure5_best_error=d5['best_error'].tolist(),
            figure5_best_alpha=d5['best_alpha'].tolist(),
            figure5_minimum=dict(lambda_value=float(d5['L'][best]), alpha=float(d5['best_alpha'][best]),
                                 rms=float(expected[best])),
            figure5_min_after_mean_minus_mean_after_min=(expected-d5['Es'].min(axis=2).mean(axis=0)).tolist())
    report['verification_scripts_sha256'] = {p.name: artifacts.digest(p) for p in HERE.glob('*.py')}
    report['command_records_sha256'] = {p.name: artifacts.digest(p) for p in HERE.glob('*.command.json')}
    report.update(status='passed', finished_utc=datetime.now(timezone.utc).isoformat(),
                  artifact_hashes={k: artifacts.tree_hashes(v) for k,v in runs.items()})
    (HERE / 'validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if args.promote:
        raise RuntimeError('Review plots first; use promote_batch.py after validation passes')
    print(json.dumps({k:v for k,v in report.items() if k != 'artifact_hashes'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
