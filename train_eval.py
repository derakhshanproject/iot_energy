from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .scalers import MinMaxScaler, StandardScaler
from .sequence import build_sequences
from .model import LSTMRegressor


@dataclass
class PreprocessResult:
    X_seq: np.ndarray
    y: np.ndarray
    energy_scaler: MinMaxScaler
    feature_scaler: StandardScaler


def preprocess_pipeline(X: np.ndarray,
                        y: np.ndarray,
                        seq_len: int,
                        moving_average_window: int = 5,
                        winsor_pct: float = 0.05) -> PreprocessResult:
    # 1) Normalize and filter target energy
    # winsorize then moving average on raw energy
    from .filters import winsorize, moving_average
    y_clean = winsorize(y, winsor_pct)
    y_clean = moving_average(y_clean, moving_average_window) if moving_average_window > 1 else y_clean

    # Fit scalers: energy Min-Max, features Standard
    e_scaler = MinMaxScaler((0.0, 1.0)).fit(y_clean.reshape(-1, 1))
    f_scaler = StandardScaler().fit(X)

    y_norm = e_scaler.transform(y_clean.reshape(-1, 1)).reshape(-1)
    X_norm = f_scaler.transform(X)

    # 2) Build sequences of length k (seq_len)
    X_seq, y_seq = build_sequences(X_norm, y_norm, seq_len)
    return PreprocessResult(X_seq=X_seq, y=y_seq, energy_scaler=e_scaler, feature_scaler=f_scaler)


def mape(pred: np.ndarray, true: np.ndarray, eps: float = 1e-8) -> float:
    denom = np.maximum(np.abs(true), eps)
    return float(np.mean(np.abs((pred - true) / denom)))


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def train_one(X: np.ndarray, y: np.ndarray, in_features: int,
              hidden: int = 64, layers: int = 1, lr: float = 1e-3, epochs: int = 10,
              batch_size: int = 64, device: str | torch.device = "cpu") -> Tuple[LSTMRegressor, Dict[str, float]]:
    model = LSTMRegressor(in_features, hidden, layers)
    model.to(device)
    ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float())
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optim.zero_grad()
            loss.backward()
            optim.step()
    return model, {"epochs": epochs}


def kfold_indices(n: int, k: int, shuffle: bool = True, seed: int = 42):
    idx = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
    fold_sizes = np.full(k, n // k)
    fold_sizes[: n % k] += 1
    current = 0
    for fold_size in fold_sizes:
        start, stop = current, current + fold_size
        val_idx = idx[start:stop]
        train_idx = np.concatenate([idx[:start], idx[stop:]])
        yield train_idx, val_idx
        current = stop


def cross_validate(X: np.ndarray, y: np.ndarray, in_features: int,
                   hidden: int, layers: int, lr: float, epochs: int,
                   kfolds: int = 5, device: str | torch.device = "cpu") -> Dict[str, float]:
    fold_acc = []
    fold_err = []
    for train_idx, val_idx in kfold_indices(len(X), kfolds):
        Xtr, Xva = X[train_idx], X[val_idx]
        ytr, yva = y[train_idx], y[val_idx]
        model, _ = train_one(Xtr, ytr, in_features, hidden, layers, lr, epochs, device=device)
        with torch.no_grad():
            pred = model(torch.from_numpy(Xva).float().to(device)).cpu().numpy()
        # Accuracy_i := 100 * (1 - MAPE_i)
        acc_i = 100.0 * (1.0 - mape(pred, yva))
        err_i = rmse(pred, yva)
        fold_acc.append(acc_i)
        fold_err.append(err_i)
    return {
        "Accuracy_CV": float(np.mean(fold_acc)),
        "Error_CV": float(np.mean(fold_err)),
    }


def retrain_on_new_data(model: LSTMRegressor,
                        X_new_seq: np.ndarray,
                        y_new: np.ndarray,
                        lr: float = 1e-4,
                        epochs: int = 3,
                        batch_size: int = 64,
                        device: str | torch.device = "cpu") -> None:
    model.to(device)
    ds = TensorDataset(torch.from_numpy(X_new_seq).float(), torch.from_numpy(y_new).float())
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optim.zero_grad()
            loss.backward()
            optim.step()

