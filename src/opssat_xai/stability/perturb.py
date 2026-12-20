"""Makes noisy copies of a segment and finds the ones that still get the same decision."""

from __future__ import annotations

from typing import Any

import numpy as np

from opssat_xai.contracts import check_matrix


def perturb_copies(x: np.ndarray, n_copies: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Make copies of a row with a little random noise in every feature."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return x[None, :] + rng.normal(0.0, float(sigma), size=(int(n_copies), x.shape[0]))


def retained_mask(detector: Any, x_clean: np.ndarray, copies: np.ndarray) -> np.ndarray:
    """True for copies that get the same decision as the original row."""
    clean = bool(detector.predict(np.asarray(x_clean, dtype=np.float64).reshape(1, -1))[0])
    return detector.predict(check_matrix(copies)) == clean
