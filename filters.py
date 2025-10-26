from __future__ import annotations
import numpy as np


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    if window > len(x):
        window = len(x)
    cumsum = np.cumsum(np.insert(x, 0, 0.0))
    ma = (cumsum[window:] - cumsum[:-window]) / float(window)
    # pad to original length by repeating edges
    pad_left = np.full((window - 1,), ma[0]) if len(ma) > 0 else np.array([x[0]])
    return np.concatenate([pad_left, ma])


def winsorize(x: np.ndarray, pct: float) -> np.ndarray:
    # pct is per tail in [0, 0.5]
    if pct <= 0:
        return x
    pct = min(max(pct, 0.0), 0.5)
    lower = np.percentile(x, 100 * pct)
    upper = np.percentile(x, 100 * (1 - pct))
    return np.clip(x, lower, upper)

