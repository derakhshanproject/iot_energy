from __future__ import annotations
import numpy as np


def ema(x: np.ndarray, alpha: float) -> np.ndarray:
    if len(x) == 0:
        return x
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def dynamic_threshold(history: np.ndarray, base_quantile: float = 0.25, ema_alpha: float = 0.2) -> float:
    """
    Compute θ from historical energy via percentile fused with EMA.
    θ = 0.5 * quantile(history, q) + 0.5 * last(EMA(history))
    """
    if len(history) == 0:
        return 0.0
    qv = float(np.quantile(history, base_quantile))
    em = ema(history, ema_alpha)
    theta = 0.5 * qv + 0.5 * float(em[-1])
    return float(theta)


def sleep_decision(predicted_energy: float, theta: float) -> bool:
    """Return True if device should enter sleep mode (E_hat_{t+1} < θ)."""
    return predicted_energy < theta

