"""Our two ways to replace a feature with a "normal" value.

R1 uses the median of the nominal training data.
R2 draws random values from the nominal training data, separately for each feature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from opssat_xai.contracts import check_matrix


@dataclass
class ReplacementStrategy:
    """Replaces chosen features of a row with R1 or R2."""

    name: str
    reference: np.ndarray | None = None   # R1: median of each feature
    pool: np.ndarray | None = None        # R2: nominal training rows to draw from
    n_draws: int = 1

    @property
    def m(self) -> int:
        """Number of rows made per call: 1 for R1, the number of draws for R2."""
        return 1 if self.name == "R1" else int(self.n_draws)

    def replace(self, x: np.ndarray, feature_idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Return copies of the row with the chosen features replaced."""
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        idx = np.asarray(feature_idx, dtype=int).reshape(-1)
        if self.name == "R1":
            if self.reference is None:
                raise ValueError("R1 needs a reference vector")
            out = x[None, :].copy()
            out[0, idx] = self.reference[idx]
            return out
        if self.name == "R2":
            if self.pool is None:
                raise ValueError("R2 needs a pool of empirical values")
            out = np.repeat(x[None, :], self.n_draws, axis=0)
            if idx.size:
                rows = rng.integers(0, self.pool.shape[0], size=(self.n_draws, idx.size))
                out[:, idx] = self.pool[rows, idx[None, :]]
            return out
        raise ValueError(f"Unknown replacement strategy '{self.name}'")

    def fully_replaced(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Replace all features."""
        return self.replace(x, np.arange(x.shape[-1]), rng)


def make_strategy(name: str, X_train_nominal: np.ndarray, n_draws: int = 20) -> ReplacementStrategy:
    """Create R1 or R2 from the scaled nominal training data."""
    X = check_matrix(X_train_nominal, "X_train_nominal")
    if name == "R1":
        return ReplacementStrategy(name="R1", reference=np.median(X, axis=0))
    if name == "R2":
        return ReplacementStrategy(name="R2", pool=X.copy(), n_draws=int(n_draws))
    raise ValueError(f"Unknown replacement strategy '{name}' (expected R1 or R2)")
