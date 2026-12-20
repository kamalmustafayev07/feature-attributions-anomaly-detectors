"""We put the detector scores on a common scale, using the nominal validation scores.

Raw scores differ a lot between detectors, so we need this for the faithfulness test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ScoreNormalizer:
    """Converts raw scores to the rank scale and the z scale."""

    reference_sorted: np.ndarray
    mean: float
    std: float

    @classmethod
    def fit(cls, reference_scores: np.ndarray) -> "ScoreNormalizer":
        """Store the reference scores with their mean and standard deviation."""
        r = np.sort(np.asarray(reference_scores, dtype=np.float64).reshape(-1))
        if r.size < 2:
            raise ValueError("need at least two reference scores")
        std = float(r.std(ddof=1))
        if std == 0.0:
            raise ValueError("reference scores are constant; z-normalization is undefined")
        return cls(reference_sorted=r, mean=float(r.mean()), std=std)

    def rank(self, scores: np.ndarray) -> np.ndarray:
        """Share of reference scores that are not higher than each score. 1.0 means no reference score is higher."""
        s = np.asarray(scores, dtype=np.float64)
        return np.searchsorted(self.reference_sorted, s, side="right") / self.reference_sorted.size

    def z(self, scores: np.ndarray) -> np.ndarray:
        """Distance from the reference mean, in standard deviations."""
        return (np.asarray(scores, dtype=np.float64) - self.mean) / self.std

    def to_dict(self) -> dict[str, Any]:
        """Return the normalizer as a plain dictionary."""
        return {"reference_sorted": self.reference_sorted.tolist(), "mean": self.mean, "std": self.std}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScoreNormalizer":
        """Rebuild a normalizer from to_dict()."""
        return cls(reference_sorted=np.asarray(d["reference_sorted"], dtype=np.float64), mean=float(d["mean"]), std=float(d["std"]))


def rank_saturation_fraction(normalizer: ScoreNormalizer, scores: np.ndarray) -> float:
    """Share of scores with rank 1.0. If there are too many, we use the z scale instead."""
    return float(np.mean(normalizer.rank(scores) >= 1.0))
