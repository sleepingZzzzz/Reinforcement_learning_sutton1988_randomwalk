"""Shared utilities for Sutton (1988) TD(lambda) replication notebooks.

This package exists to prevent the Figure_3/4/5 notebooks from diverging as you iterate.
Keep implementation details here, keep notebooks focused on experiments/plots/narrative.
"""

from .random_walk import generate_random_walk_episode, true_values_B_to_F
from .td_lambda import td_lambda_on_episode, P_of_state
from .metrics import rms_error_B_to_F
from .runlog import (
    next_exp_number,
    make_run_dir,
    snapshot_notebook,
    save_config_json,
    save_npz,
    save_figure,
)

