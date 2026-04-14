from __future__ import annotations

import numpy as np


def rms_error_B_to_F(w: np.ndarray, true_v: np.ndarray) -> float:
    return float(np.sqrt(np.mean((w - true_v) ** 2)))

