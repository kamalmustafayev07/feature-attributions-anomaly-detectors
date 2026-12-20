"""How the arrays look that go from one module to the next.

* X has one row per segment and one column per feature, already scaled.
  There are 18 features in the main run, 15 in ablation A and 12 in ablation B.
* Scores: higher means more anomalous.
* Attributions: same shape as X. Positive means the feature raises the anomaly score.
* Rankings: feature indices, from the highest attribution to the lowest.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

# columns of the faithfulness files: one row per step of a deletion or insertion curve
FAITHFULNESS_COLUMNS: tuple[str, ...] = (
    "anomaly_id", "detector", "explainer", "repeat", "strategy", "direction", "k",
    "score_raw", "score_rank", "score_z",
)

# columns of the stability file: one row per noisy copy and explainer
STABILITY_COLUMNS: tuple[str, ...] = (
    "anomaly_id", "detector", "explainer", "copy_id", "retained", "jaccard3", "jaccard5", "spearman", "rel_l2",
)

STRATEGIES: tuple[str, ...] = ("R1", "R2")
DIRECTIONS: tuple[str, ...] = ("deletion", "insertion")


@runtime_checkable
class Detector(Protocol):
    """What every detector has to offer. We only ever train on nominal rows."""

    name: str
    threshold: float | None

    def fit(self, X_nominal: np.ndarray) -> "Detector": ...

    def score(self, X: np.ndarray) -> np.ndarray: ...

    def set_threshold_from_validation(self, X_val: np.ndarray, y_val: np.ndarray, rule: str = "max_f1") -> float: ...

    def predict(self, X: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class Explainer(Protocol):
    """What every explainer has to offer: one attribution per row and feature."""

    name: str

    def attribute(self, X: np.ndarray, row_ids: np.ndarray | None = None) -> np.ndarray: ...


class TestLabels(np.ndarray):
    """Test labels with a mark on them, so we cannot use them for tuning by mistake.

    Functions that choose thresholds or settings call assert_not_test_labels() and stop if they get these.
    """

    def __new__(cls, input_array: np.ndarray) -> "TestLabels":
        obj = np.asarray(input_array).view(cls)
        obj.is_test_labels = True
        return obj

    def __array_finalize__(self, obj: object) -> None:
        self.is_test_labels = getattr(obj, "is_test_labels", True)


def mark_test_labels(y_test: np.ndarray) -> TestLabels:
    """Mark the test labels so that tuning functions refuse them."""
    return TestLabels(np.asarray(y_test))


def assert_not_test_labels(y: np.ndarray, where: str) -> None:
    """Stop with an error if the labels come from the test set."""
    if isinstance(y, TestLabels) or getattr(y, "is_test_labels", False):
        raise AssertionError(
            f"Test labels were passed to '{where}'. Thresholds and hyper-parameters are chosen on the "
            "validation set only (no test-set thresholding)."
        )


def check_matrix(X: np.ndarray, name: str = "X") -> np.ndarray:
    """Return X as a 2-D float array, or raise an error if it has a wrong shape or missing values."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"{name} must be 2-D (n, d); got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} contains NaN or inf")
    return X


def check_attribution(attr: np.ndarray, X: np.ndarray, name: str = "attribution") -> np.ndarray:
    """Check that the attributions have the same shape as X and no missing values."""
    attr = np.asarray(attr, dtype=np.float64)
    if attr.shape != X.shape:
        raise ValueError(f"{name} shape {attr.shape} does not match X shape {X.shape}")
    if not np.all(np.isfinite(attr)):
        raise ValueError(f"{name} contains NaN or inf")
    return attr
