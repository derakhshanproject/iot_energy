from __future__ import annotations
from typing import List, Tuple
import csv
import numpy as np


def load_csv(path: str, target_col: str = "energy", ignore_cols: List[str] | None = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load CSV with a header. Returns (features, target, feature_names).
    - target_col: column to use as target.
    - ignore_cols: columns to drop if present (e.g., timestamp).
    """
    ignore_cols = ignore_cols or ["timestamp"]
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError("CSV is empty or has no data rows.")
    headers = reader.fieldnames or []
    if target_col not in headers:
        raise ValueError(f"Target column '{target_col}' not found. Available: {headers}")

    feat_cols = [h for h in headers if h != target_col and h not in (ignore_cols or [])]
    X = []
    y = []
    for r in rows:
        try:
            y.append(float(r[target_col]))
        except Exception as e:
            raise ValueError(f"Non-numeric target at row: {r}") from e
        feats = []
        for c in feat_cols:
            try:
                feats.append(float(r[c]))
            except Exception as e:
                raise ValueError(f"Non-numeric feature '{c}' at row: {r}") from e
        X.append(feats)
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32)
    return X_arr, y_arr, feat_cols

