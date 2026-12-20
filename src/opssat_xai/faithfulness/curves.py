"""Builds the deletion and insertion curves. audc.py then computes their areas.

We score all changed versions of one anomaly in a single call, which is much faster.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from opssat_xai.faithfulness.replacement import ReplacementStrategy


def features_to_replace(ranking: np.ndarray, k: int, direction: str) -> np.ndarray:
    """Features to replace at step k. Deletion replaces the top k, insertion replaces all the others."""
    ranking = np.asarray(ranking, dtype=int).reshape(-1)
    if direction == "deletion":
        return ranking[:k]
    if direction == "insertion":
        return ranking[k:]
    raise ValueError(f"Unknown direction '{direction}'")


def perturbed_rows(
    x: np.ndarray, ranking: np.ndarray, strategy: ReplacementStrategy, direction: str, rng: np.random.Generator
) -> np.ndarray:
    """All changed versions of a row, from step 0 to the last feature."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    K = x.shape[0]
    blocks = [strategy.replace(x, features_to_replace(ranking, k, direction), rng) for k in range(K + 1)]
    return np.vstack(blocks)


def score_curve(
    score_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    ranking: np.ndarray,
    strategy: ReplacementStrategy,
    direction: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Score at every step for one ranking."""
    rows = perturbed_rows(x, ranking, strategy, direction, rng)
    K = np.asarray(x).reshape(-1).shape[0]
    scores = np.asarray(score_fn(rows), dtype=np.float64).reshape(K + 1, strategy.m)
    return scores.mean(axis=1)


def curves_for_anomaly(
    score_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    rankings: Sequence[tuple[str, int, np.ndarray]],
    strategies: Sequence[ReplacementStrategy],
    directions: Sequence[str],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Curves of all rankings for one anomaly, for every strategy and direction."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    K = x.shape[0]
    records: list[dict[str, Any]] = []
    for strategy in strategies:
        for direction in directions:
            blocks = [perturbed_rows(x, r, strategy, direction, rng) for _, _, r in rankings]
            batch = np.vstack(blocks)
            scores = np.asarray(score_fn(batch), dtype=np.float64).reshape(len(rankings), K + 1, strategy.m).mean(axis=2)
            for (explainer, repeat, _), curve in zip(rankings, scores):
                for k in range(K + 1):
                    records.append({
                        "explainer": explainer, "repeat": int(repeat), "strategy": strategy.name,
                        "direction": direction, "k": int(k), "score_raw": float(curve[k]),
                    })
    return records
