"""Small helper functions shared by the detectors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from opssat_xai.contracts import assert_not_test_labels, check_matrix
from opssat_xai.detectors.thresholds import choose_threshold
from opssat_xai.io import resolve


def fit_threshold(detector: Any, X_val: np.ndarray, y_val: np.ndarray, rule: str = "max_f1") -> float:
    """Score the validation set, choose the threshold and store it in the detector."""
    assert_not_test_labels(y_val, f"{detector.name}.set_threshold_from_validation")
    scores = detector.score(check_matrix(X_val, "X_val"))
    detector.threshold = choose_threshold(scores, np.asarray(y_val).astype(int), rule)
    return float(detector.threshold)


def predict_from_scores(scores: np.ndarray, threshold: float | None, name: str) -> np.ndarray:
    """True where the score reaches the threshold. Raises an error if no threshold is set."""
    if threshold is None:
        raise RuntimeError(f"{name}: call set_threshold_from_validation before predict")
    return np.asarray(scores, dtype=np.float64) >= float(threshold)


def require_fitted(model: Any, name: str) -> None:
    """Raise an error if the detector has not been trained yet."""
    if model is None:
        raise RuntimeError(f"{name}: call fit(X_nominal) first")


def save_detector(detector: Any, path: str | Path) -> Path:
    """Save a scikit-learn detector."""
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, p)
    return p


def load_detector(path: str | Path) -> Any:
    """Load a detector saved with save_detector()."""
    return joblib.load(resolve(path))
