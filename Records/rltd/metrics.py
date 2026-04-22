"""metrics.py — Evaluation metrics for the random walk prediction task.

Computes the root-mean-square (RMS) error between learned weight vector w
and the true state values over the five non-terminal states B–F, which is
the primary performance measure used in Sutton (1988) Figures 3–5.

Author:  Xiangyun Xiao
Course:  084100251 Reinforcement Learning, Spring 2026
"""

from __future__ import annotations

import numpy as np


def rms_error_B_to_F(w: np.ndarray, true_v: np.ndarray) -> float:
    return float(np.sqrt(np.mean((w - true_v) ** 2)))

