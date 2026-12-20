"""The three explainers: SHAP, DEV and RND.

Each one gives every feature an attribution. Positive means the feature raises the anomaly score.
The functions below pick the right SHAP method for a detector and save or load the results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from opssat_xai.io import resolve
from opssat_xai.seeds import int_seed


def shap_method_for(detector_name: str, cfg: dict[str, Any]) -> str:
    """Which SHAP method the config sets for this detector."""
    return str(cfg["explainers"]["shap_for_detector"][detector_name])


def build_shap_explainer(detector: Any, cfg: dict[str, Any], X_train_nominal: np.ndarray, method: str | None = None) -> Any:
    """Create the SHAP explainer for a trained detector."""
    from opssat_xai.explainers.base import score_function
    from opssat_xai.explainers.shap_kernel import KernelShapExplainer, make_background
    from opssat_xai.explainers.shap_tree import TreeShapExplainer

    method = method or shap_method_for(detector.name, cfg)
    ecfg = cfg["explainers"]
    seed = int(cfg["seed"])
    d = int(X_train_nominal.shape[1])
    if method == "shap_tree":
        return TreeShapExplainer(detector)
    if method == "shap_kernel":
        k = ecfg["shap_kernel"]
        background = make_background(X_train_nominal, int(k.get("background_size", 100)))
        return KernelShapExplainer(score_function(detector), background, n_features=d, nsamples=int(k.get("nsamples", 2048)),
                                   l1_reg=str(k.get("l1_reg", "num_features")), seed=int_seed(seed, "shap_kernel", detector.name))
    raise ValueError(f"Unknown SHAP method '{method}' (expected shap_tree or shap_kernel)")


def save_attributions(path: str | Path, **arrays: Any) -> Path:
    """Save the attributions of one detector."""
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return p


def load_attributions(path: str | Path) -> dict[str, np.ndarray]:
    """Load saved attributions."""
    with np.load(resolve(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
