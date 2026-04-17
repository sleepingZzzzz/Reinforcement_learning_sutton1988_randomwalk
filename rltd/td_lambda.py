from __future__ import annotations

from typing import List

import numpy as np

from .random_walk import State


def P_of_state(w: np.ndarray, s: State) -> float:
    """Prediction P(s). Terminal predictions are boundary conditions (A=0, G=1)."""

    if s == 0:
        return 0.0
    if s == 6:
        return 1.0
    return float(w[s - 1])  # B..F -> 0..4


def td_lambda_on_episode(
    w: np.ndarray,
    episode_states: List[State],
    *,
    alpha: float,
    lam: float,
    update: str = "online",
) -> np.ndarray:
    """Backward-view TD(lambda) with *replacing* eligibility traces for the random-walk prediction task.

    Notes:
    - This is a clean baseline implementation; if you later discover Sutton's protocol differs
      (e.g. exact trace handling or terminal update conventions), adjust here to keep all
      notebooks consistent.
    """

    if update not in ("online", "sequence"):
        raise ValueError("update must be 'online' (per-transition) or 'sequence' (update after sequence)")

    w = w.copy()
    e = np.zeros_like(w)
    dw = np.zeros_like(w)  # used for update='sequence'

    for t in range(len(episode_states) - 1):
        s_t = episode_states[t]
        s_tp1 = episode_states[t + 1]

        p_t = P_of_state(w, s_t)
        p_tp1 = P_of_state(w, s_tp1)
        delta = p_tp1 - p_t

        # Replacing traces: if a feature is visited again, its trace is set to 1
        # (rather than accumulating visit counts). This matches Sutton's random-walk
        # Figure 4 behavior and avoids trace-growth-induced instability at λ≈1.
        e *= lam
        if s_t not in (0, 6):
            e[s_t - 1] = 1.0

        if update == "online":
            w += alpha * delta * e
        else:
            # Sutton Figure 4 protocol: accumulate weight changes over a sequence,
            # then apply after the complete sequence presentation.
            dw += alpha * delta * e

    if update == "sequence":
        w += dw

    return w

