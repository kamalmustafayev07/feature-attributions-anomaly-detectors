"""TreeSHAP, which we use for Isolation Forest. It is exact and fast.

TreeSHAP explains the path length in the trees. Anomalies have short paths, so we flip the
sign. Positive values then mean "more anomalous".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shap
from sklearn.ensemble._iforest import _average_path_length  # private function, works with scikit-learn 1.9.0

from opssat_xai.contracts import check_attribution, check_matrix


def _shap_values_2d(explainer: shap.TreeExplainer, X: np.ndarray) -> np.ndarray:
    phi = np.asarray(explainer.shap_values(X))
    if phi.ndim == 3:  # some shap versions add an output dimension
        phi = phi[:, :, 0]
    return phi.astype(np.float64)


class TreeShapExplainer:
    """Explains an Isolation Forest with TreeSHAP."""

    name = "shap"
    method = "shap_tree"

    def __init__(self, detector: Any) -> None:
        if getattr(detector, "model", None) is None:
            raise RuntimeError("TreeShapExplainer needs a fitted IsolationForestDetector")
        self.detector = detector
        self.explainer = shap.TreeExplainer(detector.model)

    def attribute(self, X: np.ndarray, row_ids: np.ndarray | None = None) -> np.ndarray:
        """SHAP values with the sign flipped."""
        X = check_matrix(X)
        return check_attribution(-_shap_values_2d(self.explainer, X), X)


def check_additivity(detector: Any, X: np.ndarray, tol: float = 1e-6) -> dict[str, Any]:
    """Check that the SHAP values add up to the score of the model.

    Returns the largest error and whether it is small enough.
    """
    X = check_matrix(X)
    model = detector.model
    explainer = shap.TreeExplainer(model)
    phi = _shap_values_2d(explainer, X)
    expected = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)[0]
    c = float(_average_path_length(np.array([model.max_samples_]))[0])
    predicted = -(2.0 ** (-(phi.sum(axis=1) + expected) / c))
    actual = np.asarray(model.score_samples(X), dtype=np.float64)
    max_abs_diff = float(np.max(np.abs(actual - predicted)))
    return {"n_rows": int(X.shape[0]), "max_abs_diff": max_abs_diff, "tol": float(tol), "passed": bool(max_abs_diff <= tol)}
