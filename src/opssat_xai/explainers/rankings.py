"""Turns attributions into feature rankings for the faithfulness and stability tests."""

from __future__ import annotations

import numpy as np


def rank(attr: np.ndarray) -> np.ndarray:
    """Order the features from the highest attribution to the lowest."""
    return np.argsort(-np.asarray(attr, dtype=np.float64), axis=1, kind="stable")


def rank_abs(attr: np.ndarray) -> np.ndarray:
    """Order the features by the size of the attribution, ignoring the sign. We save it but do not use it in the main results."""
    return np.argsort(-np.abs(np.asarray(attr, dtype=np.float64)), axis=1, kind="stable")


def top_k(ranking: np.ndarray, k: int) -> np.ndarray:
    """First k features of each ranking."""
    return np.asarray(ranking)[:, :k]
