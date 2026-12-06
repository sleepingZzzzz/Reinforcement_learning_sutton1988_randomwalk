"""Select only the audited batch, preserving existing run files and indexes."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
import experiment_artifacts as artifacts
from audit_batch import check_preserved


def main():
    if (HERE / 'promotion.json').exists():
        raise RuntimeError('This batch has already been promoted')
    audit = artifacts.read_json(HERE / 'validation.json')
    visual = artifacts.read_json(HERE / 'plot_review.json')
    artifacts.require(audit['status'] == 'passed' and visual['status'] == 'passed',
                      'Both numerical and plot review must pass')
    results = {}
    # Check every input before writing any selection index.
    for label, relative in audit['runs'].items():
        run = ROOT / relative
        artifacts.require(artifacts.tree_hashes(run) == audit['artifact_hashes'][label],
                          f'Audited run changed: {label}')
        artifacts.require(label in visual['runs'], f'Plot review missing: {label}')
        artifacts.require(visual['runs'][label]['files'] ==
                          {p.name: artifacts.digest(p) for p in run.glob('*.png')},
                          f'Plots changed since visual review: {label}')
        artifacts.validate_run(run, int(label[6]))
    check_preserved()
    for label, relative in audit['runs'].items():
        figure = int(label[6])
        run = ROOT / relative
        mode = 'one_seed' if label.endswith('_single') else 'multi_seeds'
        parent = ROOT / f'src/Figure_{figure}/results' / mode
        index = parent / 'final.json'
        if index.exists():
            backup = HERE / 'previous_indexes' / f'figure{figure}_{mode}.json'
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(index, backup)
        destination = artifacts.promote(run, figure)
        artifacts.require(artifacts.tree_hashes(destination) == audit['artifact_hashes'][label],
                          f'Copy differs: {label}')
        selected = artifacts.read_json(index)
        artifacts.require(selected['run'] == destination.name and
                          selected['files'] == artifacts.tree_hashes(destination), 'Final index mismatch')
        results[label] = dict(source=relative, destination=destination.relative_to(ROOT).as_posix(),
                             index=index.relative_to(ROOT).as_posix(), hashes_equal=True,
                             action='reused_existing' if destination == run.resolve() else 'copied')
    report = dict(status='passed', completed_utc=datetime.now(timezone.utc).isoformat(),
                  results=results, preserved_file_counts=check_preserved())
    (HERE / 'promotion.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
