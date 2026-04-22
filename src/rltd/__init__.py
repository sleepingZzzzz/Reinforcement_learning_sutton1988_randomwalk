"""rltd — Shared library for replicating Sutton (1988) TD(lambda) experiments.

This package centralizes the core algorithm, environment, and evaluation
logic used by the Figure 3/4/5 notebooks.  Keeping the implementation in
one place ensures that all three experiments stay consistent as the code
evolves across iterations.

Author:  Xiangyun Xiao
Course:  084100251 Reinforcement Learning, Spring 2026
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

