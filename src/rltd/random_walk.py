"""random_walk.py — 7-state bounded random walk environment (Sutton 1988).

Implements the symmetric random walk over states A(0)–G(6) with absorbing
boundaries at A (outcome z=0) and G (outcome z=1).  Every episode starts
from the centre state D(3) and transitions left or right with equal
probability 0.5.  Also provides the closed-form true values for states
B–F, i.e. v*(s) = s/6.

Author:  Xiangyun Xiao
Course:  084100251 Reinforcement Learning, Spring 2026
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

State = int  # 0..6 for A..G


def generate_random_walk_episode(rng: np.random.Generator) -> Tuple[List[State], int]:
    """Sutton (1988) bounded random walk from D to terminal A/G.

    Returns:
      - states visited including terminal
      - terminal outcome z in {0, 1} (A->0, G->1)
    """

    s: State = 3  # D
    states: List[State] = [s]
    while s not in (0, 6):
        s = s + (-1 if rng.random() < 0.5 else 1)
        states.append(s)
    z = 0 if s == 0 else 1
    return states, z


def true_values_B_to_F() -> np.ndarray:
    """True probability of terminating at G for B..F in the symmetric 7-state walk."""

    return np.array([1, 2, 3, 4, 5], dtype=float) / 6.0

