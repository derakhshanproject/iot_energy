from __future__ import annotations
from typing import Tuple
import numpy as np


class MinMaxScaler:
    def __init__(self, feature_range: Tuple[float, float] = (0.0, 1.0)):
        self.min_: np.ndarray | None = None
        self.max_: np.ndarray | None = None
        self.range_ = feature_range

    def fit(self, X: np.ndarray) -> "MinMaxScaler":
        X = np.asarray(X, dtype=np.float32)
        self.min_ = np.min(X, axis=0)
        self.max_ = np.max(X, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if self.min_ is None or self.max_ is None:
            raise RuntimeError("MinMaxScaler must be fit before transform.")
        data_range = np.where((self.max_ - self.min_) == 0.0, 1.0, (self.max_ - self.min_))
        a, b = self.range_
        X_scaled = (X - self.min_) / data_range
        return a + X_scaled * (b - a)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        X_scaled = np.asarray(X_scaled, dtype=np.float32)
        if self.min_ is None or self.max_ is None:
            raise RuntimeError("MinMaxScaler must be fit before inverse_transform.")
        data_range = np.where((self.max_ - self.min_) == 0.0, 1.0, (self.max_ - self.min_))
        a, b = self.range_
        X01 = (X_scaled - a) / (b - a)
        return X01 * data_range + self.min_


class StandardScaler:
    def __init__(self):
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = np.asarray(X, dtype=np.float32)
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.std_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScaler must be fit before transform.")
        return (X - self.mean_) / self.std_

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float32)
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScaler must be fit before inverse_transform.")
        return Z * self.std_ + self.mean_

