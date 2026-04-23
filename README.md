# Project 1 — Sutton (1988) TD(λ) Replication (Figures 3–5)

This repository replicates Sutton (1988) Figures **3**, **4**, and **5** for TD(λ) on the bounded random-walk prediction task.

- **Final report (PDF)**: `NeurReps_2024_Template/out/pmlr-sample.pdf`
- **Runnable code (submission entrypoint)**: `src/` (run `.py` files directly)
- **Original notebooks + experiment records**: `Records/` (for traceability only; not required to run)
- **Reference images (Sutton figures)**: `sutton_picture/`
- **Detailed pitfalls log**: `pitfall.md`

> Note: In the final submission folder, we keep only `NeurReps_2024_Template/`, `Records/`, `src/`, and `sutton_picture/`.

## Repository layout

- `src/Figure_3/`
  - `Figure_3.py` (one seed)
  - `Figure_3_seeds.py` (multi-seed)
  - `config.json` (configuration used by the scripts)
- `src/Figure_4/`
  - `Figure_4.py` (one seed)
  - `Figure_4_seeds.py` (multi-seed, also produces an `.npz` used for Figure 5)
  - `config.json`
- `src/Figure_5/`
  - `Figure_5.py` (one seed)
  - `Figure_5_rapid.py` (multi-seed / rapid)
  - `config.json`
- `src/rltd/`: shared random-walk + TD(λ) utilities used by the above scripts

## Environment setup

We provide a conda environment file.

```bash
conda env create -f environment.yml
conda activate RL_P1
```

Optional (if you prefer pip): you can export a pip-style requirements file from the conda env.

```bash
python -m pip freeze > requirements.txt
```

## Quick start (run the replications)

All scripts are run with plain Python; each script loads its parameters from the `config.json` in the same folder.

### Figure 3

```bash
python src/Figure_3/Figure_3.py
python src/Figure_3/Figure_3_seeds.py
```

- **Outputs**: saved under `src/Figure_3/results/` (created if missing).

### Figure 4

```bash
python src/Figure_4/Figure_4.py
python src/Figure_4/Figure_4_seeds.py
```

- **Outputs**: saved under `src/Figure_4/results/` (created if missing).
- **Extra artifact**: the multi-seed run also saves an `.npz` under `src/Figure_4/results/multi_seeds/npz/` for Figure 5.

### Figure 5

```bash
python src/Figure_5/Figure_5.py
python src/Figure_5/Figure_5_rapid.py
```

- **Outputs**: saved under `src/Figure_5/results/` (created if missing).

## What to check after running (expected artifacts)

After running all scripts once, you should see (at minimum) the replicated plots in:

- `src/Figure_3/results/`
- `src/Figure_4/results/`
- `src/Figure_5/results/`

and the final PDF at `NeurReps_2024_Template/out/pmlr-sample.pdf`.

## Build the PDF report (optional)

If you want to rebuild the PDF from source:

```bash
cd NeurReps_2024_Template
latexmk -pdf -interaction=nonstopmode -halt-on-error pmlr-sample.tex
```

The output PDF is `NeurReps_2024_Template/out/pmlr-sample.pdf` (depending on your `latexmk` configuration, it may also appear in the template folder).

