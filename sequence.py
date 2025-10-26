from __future__ import annotations
from typing import Tuple
import numpy as np


def build_sequences(features: np.ndarray, target: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build time sequences of length k.
    features: shape (N, F)
    target: shape (N,)
    Returns X_seq (M, k, F) and y (M,)
    In.Seq = {E_{t-k}, ..., E_t} generalized to multivariate features.
    """
    assert len(features) == len(target)
    N = len(target)
    if N <= k:
        raise ValueError("Not enough samples to build sequences of length k.")
    X_list = []
    y_list = []
    for t in range(k, N):
        X_list.append(features[t - k:t])
        y_list.append(target[t])  # predict E_{t}
    X_seq = np.stack(X_list, axis=0)
    y = np.asarray(y_list, dtype=features.dtype)
    return X_seq, y

