# Project 1 — Sutton (1988) TD(λ) Replication

This workspace contains three notebooks for reproducing Sutton (1988) Figures 3–5:

- `Figure_3/Figure_3.ipynb`
- `Figure_4/Figure_4.ipynb`
- `Figure_5/Figure_5.ipynb`

## Iteration workflow (expN + git)

Each notebook supports an iteration snapshot workflow:

1. Run the notebook until you generate the target plot.
2. Update the **iteration log** markdown cell in that notebook.
3. Call the snapshot helper (auto-numbered) to create `expN/run_<timestamp>/` and save:
   - a copy of the notebook
   - `config.json` (the run configuration you pass)
   - `artifacts.npz` (arrays you pass)
   - plot images (figures you pass)

`expN/` is designed for experiment artifacts. Git is used for tracking code/narrative changes over time.

## Shared code

Common implementation is centralized in `rltd/` to prevent the three notebooks from diverging.

