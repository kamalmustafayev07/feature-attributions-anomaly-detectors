"""KernelSHAP, used for every detector except Isolation Forest.

It works with any model but is slow, because it calls the detector many times per row.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import shap

from opssat_xai.contracts import check_attribution, check_matrix
from opssat_xai.seeds import int_seed


def make_background(X_train_nominal: np.ndarray, size: int = 100) -> Any:
    """Sum up the nominal training data in a few centres. SHAP uses them as "normal" values."""
    X = check_matrix(X_train_nominal)
    return shap.kmeans(X, int(min(size, X.shape[0])))


class KernelShapExplainer:
    """Explains the anomaly score of a detector with KernelSHAP."""

    name = "shap"
    method = "shap_kernel"

    def __init__(
        self,
        score_fn: Callable[[np.ndarray], np.ndarray],
        background: Any,
        n_features: int,
        nsamples: int = 2048,
        l1_reg: str = "num_features",
        seed: int = 0,
    ) -> None:
        self.score_fn = score_fn
        self.background = background
        self.n_features = int(n_features)
        self.nsamples = int(nsamples)
        self.l1_reg = f"num_features({self.n_features})" if l1_reg == "num_features" else l1_reg
        self.seed = int(seed)
        self.explainer = shap.KernelExplainer(score_fn, background)

    def attribute(self, X: np.ndarray, row_ids: np.ndarray | None = None) -> np.ndarray:
        """Explain the rows one by one. Each row has its own fixed seed, so we get the same result every time."""
        X = check_matrix(X)
        n, d = X.shape
        ids = np.arange(n) if row_ids is None else np.asarray(row_ids)
        out = np.empty((n, d), dtype=np.float64)
        for i in range(n):
            np.random.seed(int_seed(self.seed, "kernel", int(ids[i])))
            sv = self.explainer.shap_values(X[i:i + 1], nsamples=self.nsamples, l1_reg=self.l1_reg, silent=True)
            out[i] = np.asarray(sv, dtype=np.float64).reshape(-1)[:d]
        return check_attribution(out, X)

    def expected_value(self) -> float:
        """Average score of the background data."""
        return float(np.asarray(self.explainer.expected_value).reshape(-1)[0])
