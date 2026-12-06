"""Run the approved experiment batch; promotion is a separate audited step."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
import experiment_artifacts as artifacts


def write(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2), encoding='utf-8')


def execute(label, script, output, extra=()):
    parent = ROOT / output
    before = set(parent.glob('run_*'))
    command = [sys.executable, '-B', '-X', 'utf8', '-u', str(ROOT / script),
               '--output-dir', str(parent), '--no-show', *map(str, extra)]
    entry = dict(command=command, started_utc=datetime.now(timezone.utc).isoformat())
    write(label + '.command.json', entry)
    started = time.perf_counter()
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    with (HERE / (label + '.log')).open('w', encoding='utf-8') as log:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    entry.update(exit_code=result.returncode, seconds=time.perf_counter()-started,
                 finished_utc=datetime.now(timezone.utc).isoformat())
    created = set(parent.glob('run_*')) - before
    entry['runs'] = [p.relative_to(ROOT).as_posix() for p in sorted(created)]
    write(label + '.command.json', entry)
    if result.returncode or len(created) != 1:
        raise RuntimeError(f'{label} failed; inspect its log and command record')
    run = created.pop()
    print(label, run.relative_to(ROOT), f"{entry['seconds']:.1f}s", flush=True)
    return run


def figure4_and_5():
    run4 = execute('figure4_multi', 'src/Figure_4/Figure_4_seeds.py',
                   'Records/Figure_4/multi_seeds', ['--full-grid'])
    artifacts.validate_run(run4, 4)
    run5 = execute('figure5_multi', 'src/Figure_5/Figure_5_rapid.py',
                   'Records/Figure_5/multi_seeds', ['--run-dir', run4])
    artifacts.validate_run(run5, 5)
    return run4, run5


def main():
    if (HERE / 'batch.json').exists():
        raise RuntimeError('This batch already exists; refusing an implicit repeat')
    paths = {
        'figure3_single': ROOT / 'src/Figure_3/results/one_seed/run_20261130T135243_826660Z',
        'figure4_single': ROOT / 'src/Figure_4/results/one_seed/run_20261205T012608_537544Z',
    }
    for label, run in paths.items():
        figure = int(label[6])
        artifacts.validate_run(run, figure)
        for name in (f'src/Figure_{figure}/experiment.py', 'src/rltd/random_walk.py',
                     'src/rltd/td_lambda.py', 'src/rltd/metrics.py'):
            if artifacts.digest(ROOT / name) != artifacts.digest(run / 'source' / name):
                raise RuntimeError(f'Reused core source differs: {name}')
        print('Validated reusable', label, flush=True)
    baseline = {}
    for figure in (3, 4, 5):
        directory = ROOT / f'src/Figure_{figure}/results'
        baseline.update({p.relative_to(ROOT).as_posix(): artifacts.digest(p)
                         for p in directory.rglob('*') if p.is_file()})
    write('baseline_hashes.json', baseline)
    state = dict(status='running', tests={'passed': 28, 'seconds': 14.379},
                 reused=list(paths), paths={k:v.relative_to(ROOT).as_posix() for k,v in paths.items()})
    write('batch.json', state)
    try:
        paths['figure5_single'] = execute('figure5_single', 'src/Figure_5/Figure_5_rapid.py',
            'Records/Figure_5/one_seed', ['--run-dir', paths['figure4_single']])
        artifacts.validate_run(paths['figure5_single'], 5)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f3 = pool.submit(execute, 'figure3_multi', 'src/Figure_3/Figure_3_seeds.py',
                             'Records/Figure_3/multi_seeds')
            f45 = pool.submit(figure4_and_5)
            paths['figure4_multi'], paths['figure5_multi'] = f45.result()
            paths['figure3_multi'] = f3.result()
        for label, run in paths.items():
            artifacts.validate_run(run, int(label[6]))
        state['status'] = 'computed_and_structurally_validated'
    except Exception as exc:
        state.update(status='failed', error=repr(exc))
        raise
    finally:
        state['paths'] = {k:v.relative_to(ROOT).as_posix() for k,v in paths.items()}
        write('batch.json', state)


if __name__ == '__main__':
    main()
