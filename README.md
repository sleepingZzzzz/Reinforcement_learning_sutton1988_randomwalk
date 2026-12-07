# Sutton (1988) TD(λ): Random-Walk Replication

Read the [reproduction report (PDF)](report/report.pdf) or its [LaTeX source](report/report.tex).

This project studies how the trace parameter λ, learning rate α, and update schedule affect prediction error in the bounded random-walk experiments from [Sutton (1988), *Learning to Predict by the Methods of Temporal Differences*](https://doi.org/10.1007/BF00115009).

It implements the experiments associated with Figures 3–5, records single-seed and 100-seed results, and checks the numerical calculations independently. Figure 3 follows the increasing trend of the paper's corrected figure, but its absolute RMS values remain lower. The cause of that discrepancy is unresolved.

The original individual course project covers the random-walk environment, TD(λ) implementation, parameter sweeps, plots, and analysis. The current workflow adds explicit convergence diagnostics, source snapshots, saved trajectories, result validation, and selection of final runs. This is a reproduction study; it does not introduce a new learning algorithm.

## Experiment definitions

Each episode starts at D in a seven-state walk, A–G, and moves left or right with equal probability. A and G terminate the episode with outcomes 0 and 1. Five weights predict the values of B–F, whose true values are `[1, 2, 3, 4, 5] / 6`. Terminal predictions are fixed at 0 and 1.

A **training set contains 10 episodes**. Each set starts from its own weight vector initialized to 0.5. RMS is computed across B–F for that set, then averaged across sets. It is not RMS computed after pooling all prediction errors.

| Experiment | Learning and evaluation | Parameter grid |
|---|---|---|
| Figure 3 | Repeat a fixed training set; hold weights fixed across the set and apply its accumulated update once per epoch. Evaluate after convergence. | 11 λ values from 0 to 1; initial α=0.03; residual tolerance `1e-6`; at most 10,000 epochs |
| Figure 4 | Present each set once; hold weights fixed within each episode and update at its end. Evaluate after the set's 10 episodes. | λ=`[0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1]`; 13 α values from 0 to 0.6 in steps of 0.05 |
| Figure 5 | Use the Figure 4 protocol on the full grid. Average across seeds first, then select the α with the lowest mean RMS for each λ. | 11 λ values from 0 to 1; the same 13 α values |

The selected runs use **100 training sets per seed**: seed 2 for the single-seed results and seeds 0–99 for the multi-seed results. Parameter combinations within a seed reuse the same trajectories. The single-seed result is therefore also represented by seed 2 in the multi-seed run.

The old report's `n_sets=2100` statement is not supported by the located run records. Archived configurations from April 2026 and the original tracked Figure 3 configuration use 100. Increasing `n_sets` adds independently initialized training sets to the average; it does not give each fitted weight vector more than 10 episodes.

## Selected results

These are this project's measurements, not values extracted from the original paper.

| Measurement | Single seed 2 | Mean over seeds 0–99 |
|---|---:|---:|
| Figure 3, λ=0 | 0.128342 | 0.121425 |
| Figure 3, λ=1 | 0.182235 | 0.174967 |
| Figure 5, lowest grid-selected RMS | 0.088439 | 0.087461 |
| Figure 5, coordinates of that minimum | λ=0.2, α=0.2 | λ=0.2, α=0.2 |

The Figure 3 and Figure 4 single-seed runs were reused after validation. Their 100-seed runs were recomputed on December 6, 2026. Both Figure 5 results were derived from the corresponding complete Figure 4 grids.

### Figure 3: RMS at convergence

![Figure 3: mean RMS and one standard deviation across 100 seeds](src/Figure_3/results/multi_seeds/run_20261206T024542_775270Z/figure3_mean_std_full.png)

The mean increases from approximately 0.1214 to 0.1750. The λ=1 reference line comes from the same run; it is not an additional independently executed baseline.

### Figure 4: learning-rate sensitivity

![Figure 4: mean RMS and one standard deviation for selected lambda values](src/Figure_4/results/multi_seeds/run_20261206T024542_779777Z/figure4_band_ylim.png)

This view limits the vertical axis to show the low-error region. The [full-range plot](src/Figure_4/results/multi_seeds/run_20261206T024542_779777Z/figure4_band_full.png) retains the large errors and variability at high α. The bands show one standard deviation across seed-level means, not confidence intervals.

### Figure 5: selecting α from the mean error surface

![Figure 5: lowest mean RMS over the discrete alpha grid](src/Figure_5/results/multi_seeds/run_20261206T025151_110044Z/figure5.png)

The minimum is restricted to the tested grid. The same samples are used to select and evaluate α, so this is not an independent test-set estimate or a claim about a continuous optimum.

### Final result indexes

Each index identifies one selected run and its file hashes. Older flat files under `results/` remain historical artifacts; use these indexes to identify the selected results.

| Figure | Single seed | Multiple seeds |
|---|---|---|
| 3 | [final.json](src/Figure_3/results/one_seed/final.json) | [final.json](src/Figure_3/results/multi_seeds/final.json) |
| 4 | [final.json](src/Figure_4/results/one_seed/final.json) | [final.json](src/Figure_4/results/multi_seeds/final.json) |
| 5 | [final.json](src/Figure_5/results/one_seed/final.json) | [final.json](src/Figure_5/results/multi_seeds/final.json) |

Runs retain configuration, numerical arrays, metadata, source snapshots, and plots. Figure 3 also saves weights and per-training-set convergence diagnostics. Figure 4 saves trajectories and the per-seed full-grid supplement. Derived Figure 5 runs contain a hashed copy of their required Figure 4 inputs.

## Validation and limitations

The [formal validation report](Records/final_validation_20261206/validation.json) and [selection manifest](Records/final_validation_20261206/promotion.json) record the December 6 checks:

- All 28 regression tests passed.
- All 110,000 Figure 3 seed/λ/training-set combinations passed an independent forward-return residual check below `1e-6`.
- Independent forward-return replay of all 14,300 Figure 4 seed/λ/α combinations differed from saved RMS values by at most `2.3e-13`.
- The selected single-seed results exactly match seed 2 in the multi-seed arrays. Figure 3 and Figure 4 use identical saved trajectories for matching seeds.
- Fifteen plots were inspected, and copied result files matched their source hashes.

These checks establish consistency with the recorded implementation and data. They do not establish numerical agreement with Sutton's figures. In particular, the Figure 3 discrepancy has not been attributed to a specific cause. PRNG, hardware, or environment differences remain unverified explanations. See [analysis and evidence notes](pitfall.md) for the convergence audit, historical claims, and interpretation limits.

## Environment

The experiments were run in the existing `RL_P1` Conda environment on Windows, with Python 3.12.13 and NumPy 2.4.3 recorded in run metadata. The [environment specification](environment.yml) includes NumPy, Matplotlib, and the notebook tools, but does not pin every package version. A clean environment rebuild has not been validated.

For a new environment:

```powershell
conda env create -f environment.yml
```

All commands below are run from the repository root. Use the activated Conda environment or `conda run`; invoking an environment's Python executable outside its initialized environment was not a reliable setup in this Windows checkout. For headless plotting in PowerShell:

```powershell
$env:MPLBACKEND = "Agg"
```

## Run a representative example

### Derive Figure 5 from a selected result, without training

This is the shortest execution path. It requires the selected Figure 4 single-seed run and its `final.json`, both linked above.

```powershell
conda run -n RL_P1 --no-capture-output python -B -X utf8 src/Figure_5/Figure_5_rapid.py --final-index src/Figure_4/results/one_seed/final.json --output-dir Records/Figure_5/one_seed --no-show
```

The command creates a new `Records/Figure_5/one_seed/run_<UTC timestamp>/` containing the curve, arrays, configuration, metadata, and copied inputs. It does not retrain Figure 4 or change the selected final run.

### Run new single-seed experiments

```powershell
conda run -n RL_P1 --no-capture-output python -B -X utf8 src/Figure_3/Figure_3.py --output-dir Records/Figure_3/one_seed --no-show
conda run -n RL_P1 --no-capture-output python -B -X utf8 src/Figure_4/Figure_4.py --full-grid --output-dir Records/Figure_4/one_seed --no-show
```

Each command prints its new run directory. Figure 4's `--full-grid` computes the three additional λ rows and saves `figure5_grid.npz` with the per-seed values needed by Figure 5.

To derive Figure 5 from this **new** Figure 4 run, use `--run-dir` with the exact printed directory instead of `--final-index`. An unselected new run does not replace the data referenced by an existing final index. A base eight-λ run is insufficient for the standard Figure 5 curve.

### Full multi-seed sweeps

These commands use seeds 0–99 and are not quick smoke checks. Figure 3 performs 110,000 convergence fits.

```powershell
conda run -n RL_P1 --no-capture-output python -B -X utf8 src/Figure_3/Figure_3_seeds.py --output-dir Records/Figure_3/multi_seeds --no-show
conda run -n RL_P1 --no-capture-output python -B -X utf8 src/Figure_4/Figure_4_seeds.py --full-grid --output-dir Records/Figure_4/multi_seeds --no-show
```

Derive Figure 5 from the resulting Figure 4 directory with `Figure_5_rapid.py --run-dir`. The independent `Figure_5.py` entrypoint is also available; it trains the full grid again and supports `--multi-seeds`. It is unnecessary when a validated full Figure 4 grid already exists.

## Results, redraws, and final selection

The commands above explicitly write working runs to `Records/`. If `--output-dir` is omitted, the current entrypoints default to `src/Figure_N/results/one_seed/` or `multi_seeds/`. Either location receives a new timestamped run directory; creating a run does not update `final.json`.

Use `src/experiment_artifacts.py redraw` to plot saved arrays without training. For example, to redraw the selected Figure 4 multi-seed run:

```powershell
conda run -n RL_P1 --no-capture-output python -B -X utf8 src/experiment_artifacts.py redraw --figure 4 --run-dir src/Figure_4/results/multi_seeds/run_20261206T024542_779777Z
```

The redraw is saved under `Records/Figure_4/plots/redraw_<UTC timestamp>/`. The source run remains unchanged.

After reviewing a new run's completion status, arrays, and plots, use the `promote` subcommand with `--figure` and its explicit `--run-dir`. Promotion validates and copies the run to the corresponding `src/Figure_N/results/` directory and updates that mode's `final.json`. It refuses to overwrite another existing run directory. It is an artifact consistency check, not automatic scientific acceptance.

## Tests

```powershell
conda run -n RL_P1 --no-capture-output python -B -X utf8 -m unittest discover -s tests -v
```

The suite covers update rules, convergence failure states, independent fixed points, grid ordering, full-grid completion, Figure 5 selection, and artifact validation. Tests use temporary outputs, including transient `.figure4_test_*` and `.figure5_test_*` directories; they do not run the formal 100-seed sweeps.

## Reports and historical material

The [reproduction report](report/report.pdf) presents the selected results, experimental protocols, numerical validation, and remaining limitations. It uses the NeurIPS 2026 preprint style; this formatting does not imply submission, acceptance, or publication. The manuscript entrypoint is [report.tex](report/report.tex). The original [template example](report/neurips_2026.tex), style file, and checklist remain available as reference material.

The report uses the selected plots under `src/Figure_N/results/` and the attributed [corrected Sutton Figure 3](report/assets/sutton_1988_corrected_figure3.png). These inputs must accompany the source. The [independent audit arrays](Records/final_validation_20261206/independent_audit_arrays.npz) supplement the validation manifest.

### Build the report

With an existing LaTeX installation providing `latexmk` and `pdflatex`, run this from the repository root:

```powershell
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir=out report/report.tex
```

This writes the compiled PDF and intermediate files to `report/out/`, which is ignored by Git. After a successful build and visual review, refresh the stable PDF entrypoint:

```powershell
Copy-Item -LiteralPath report/out/report.pdf -Destination report/report.pdf
```

The final PDF is included explicitly; build logs, extracted text, and page previews remain local. Building the report does not run any experiments.

### Repository map

| Location | Purpose |
|---|---|
| `src/rltd/` | Shared random-walk environment, TD updates, metrics, and run logging |
| `src/Figure_3/`, `src/Figure_4/`, `src/Figure_5/` | Experiment entrypoints, configuration, plotting, and selected results |
| `src/experiment_artifacts.py` | Validate, redraw, and promote explicit saved runs |
| `tests/` | Small regression tests |
| `report/` | Current manuscript, reviewed PDF, template files, and required reference image |
| `Records/` | Historical notebooks and experiment records, plus local working runs |
| `Records/final_validation_20261206/` | Records and scripts from the completed validation campaign |
| `pitfall.md` | Analysis notes and the evidence limits of historical explanations |

The validation batch scripts preserve the completed campaign and are not general quick-start entrypoints. Historical notebooks may depend on `Records/rltd/`. Source snapshots and copied inputs inside selected runs are retained for provenance and hash validation, even where they duplicate current code or upstream data.

The root-level `report.pdf`, old course-report directories, submission copies, and unused reference images remain local archival material excluded by the current Git rules. The old PDFs have not been rebuilt and are not the current report. Historical files are preserved; the selected result indexes and `report/report.pdf` identify the current deliverables.

