"""Picks the cases we look at more closely: disagreements between SHAP and DEV, and false alarms."""

from __future__ import annotations

import numpy as np
import pandas as pd

from opssat_xai.explainers.rankings import rank
from opssat_xai.stability.metrics import jaccard_topk


def disagreement_mask(attr_a: np.ndarray, attr_b: np.ndarray, top_k: int = 3, jaccard_threshold: float = 0.34) -> np.ndarray:
    """True if the top feature differs or the top features hardly overlap."""
    ra, rb = rank(attr_a), rank(attr_b)
    top1_differs = ra[:, 0] != rb[:, 0]
    jac = np.array([jaccard_topk(ra[i], rb[i], top_k) for i in range(ra.shape[0])])
    return top1_differs | (jac < jaccard_threshold)


def false_positive_indices(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Nominal rows that raised an alarm."""
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(bool)
    return np.flatnonzero((y == 0) & pred)


def top_features_table(attr: np.ndarray, feature_names: list[str], row_ids: np.ndarray, k: int = 3, prefix: str = "top") -> pd.DataFrame:
    """Table with the top features of each row."""
    r = rank(attr)
    data = {"row_id": np.asarray(row_ids)}
    for j in range(k):
        data[f"{prefix}{j + 1}"] = [feature_names[i] for i in r[:, j]]
    return pd.DataFrame(data)
