"""Split the data into training, validation and test sets.

We hold out 20% of the nominal training segments from each channel and add all training
anomalies to form the validation set. Detectors are trained on the remaining nominal
segments. The official test set is never changed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from opssat_xai.io import read_json, write_json
from opssat_xai.seeds import rng


@dataclass
class Splits:
    """Row numbers of each split."""

    train_nominal: np.ndarray
    val_nominal: np.ndarray
    val_anomaly: np.ndarray
    test: np.ndarray
    seed: int
    validation_fraction: float
    stratify_by: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def val(self) -> np.ndarray:
        """All validation rows: first the nominal ones, then the anomalies."""
        return np.concatenate([self.val_nominal, self.val_anomaly])


def stratified_holdout(idx: np.ndarray, strata: np.ndarray, fraction: float, generator: np.random.Generator) -> np.ndarray:
    """Pick the same share of rows at random from each group."""
    held: list[np.ndarray] = []
    for s in sorted(set(strata.tolist()), key=str):
        members = idx[strata == s]
        n_hold = int(round(fraction * len(members)))
        if n_hold == 0:
            continue
        chosen = generator.permutation(members)[:n_hold]
        held.append(np.sort(chosen))
    return np.sort(np.concatenate(held)) if held else np.array([], dtype=int)


def make_splits(y: np.ndarray, train: np.ndarray, channel: np.ndarray, cfg: dict[str, Any], seed: int) -> Splits:
    """Build all splits from the official train column."""
    y = np.asarray(y).astype(int)
    train = np.asarray(train).astype(bool)
    channel = np.asarray(channel)
    frac = float(cfg["splits"]["validation_fraction"])
    stratify_by = str(cfg["splits"].get("stratify_by", "channel"))
    all_idx = np.arange(len(y))
    train_nom = all_idx[train & (y == 0)]
    train_anom = all_idx[train & (y == 1)]
    test = all_idx[~train]
    generator = rng(seed, "validation_holdout")
    val_nom = stratified_holdout(train_nom, channel[train_nom], frac, generator)
    remaining = np.setdiff1d(train_nom, val_nom)
    splits = Splits(
        train_nominal=remaining,
        val_nominal=val_nom,
        val_anomaly=train_anom,
        test=test,
        seed=int(seed),
        validation_fraction=frac,
        stratify_by=stratify_by,
    )
    splits.counts = {
        "train_nominal": int(len(remaining)),
        "val_nominal": int(len(val_nom)),
        "val_anomaly": int(len(train_anom)),
        "val": int(len(val_nom) + len(train_anom)),
        "test": int(len(test)),
        "test_anomaly": int((y[test] == 1).sum()),
    }
    validate_splits(splits, y, train)
    return splits


def validate_splits(splits: Splits, y: np.ndarray, train: np.ndarray) -> None:
    """Check that the splits do not overlap and that each one holds the right rows."""
    parts = [splits.train_nominal, splits.val_nominal, splits.val_anomaly, splits.test]
    union = np.concatenate(parts)
    if len(np.unique(union)) != len(union):
        raise AssertionError("Split indices overlap")
    if len(union) != len(y):
        raise AssertionError("Split indices do not cover every row exactly once")
    if np.any(y[splits.train_nominal] != 0) or np.any(y[splits.val_nominal] != 0):
        raise AssertionError("A nominal split contains anomalies")
    if not np.all(train[splits.train_nominal]) or not np.all(train[splits.val]):
        raise AssertionError("Validation/train-nominal rows must come from train == True")
    if np.any(train[splits.test]):
        raise AssertionError("Test rows must have train == False")
    expected_anom = np.flatnonzero(np.asarray(train) & (np.asarray(y) == 1))
    if not np.array_equal(np.sort(splits.val_anomaly), expected_anom):
        raise AssertionError("Validation must contain ALL training anomalies")


def save_splits(splits: Splits, path: str | Path) -> Path:
    """Save the splits as JSON."""
    payload = asdict(splits)
    for k in ("train_nominal", "val_nominal", "val_anomaly", "test"):
        payload[k] = [int(i) for i in payload[k]]
    return write_json(path, payload)


def load_splits(path: str | Path) -> Splits:
    """Load saved splits."""
    payload = read_json(path)
    return Splits(
        train_nominal=np.asarray(payload["train_nominal"], dtype=int),
        val_nominal=np.asarray(payload["val_nominal"], dtype=int),
        val_anomaly=np.asarray(payload["val_anomaly"], dtype=int),
        test=np.asarray(payload["test"], dtype=int),
        seed=int(payload["seed"]),
        validation_fraction=float(payload["validation_fraction"]),
        stratify_by=str(payload["stratify_by"]),
        counts={k: int(v) for k, v in payload.get("counts", {}).items()},
    )


def splits_equal(a: Splits, b: Splits) -> bool:
    """Check whether two splits are the same."""
    return all(
        np.array_equal(getattr(a, k), getattr(b, k)) for k in ("train_nominal", "val_nominal", "val_anomaly", "test")
    )
