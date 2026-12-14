"""Plain helpers shared by the explainer classes (no base-class hierarchy)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from opssat_xai.contracts import check_attribution, check_matrix
from opssat_xai.io import resolve


def score_function(detector: Any) -> Callable[[np.ndarray], np.ndarray]:
    """``lambda Z: detector.score(Z)`` accepting any array-like (what shap passes in)."""

    def f(Z: np.ndarray) -> np.ndarray:
        return detector.score(check_matrix(np.asarray(Z, dtype=np.float64)))

    return f


def explain_with_checkpoint(
    explainer: Any,
    X: np.ndarray,
    row_ids: np.ndarray,
    checkpoint_path: str | Path,
    every: int = 10,
    log: Callable[[str], None] | None = None,
    fingerprint: str = "",
) -> np.ndarray:
    """Explain ``X`` row by row, saving ``.npz`` checkpoints every ``every`` rows and resuming if one exists.

    A checkpoint is resumed only if its ``row_ids``, ``X`` and ``fingerprint`` match; otherwise it is overwritten.
    """
    X = check_matrix(X)
    row_ids = np.asarray(row_ids)
    n, d = X.shape
    attr = np.full((n, d), np.nan)
    done = np.zeros(n, dtype=bool)
    path = resolve(checkpoint_path)
    if path.exists():
        with np.load(path, allow_pickle=False) as ck:
            same_rows = ck["attr"].shape == (n, d) and np.array_equal(ck["row_ids"], row_ids)
            same_X = "X" in ck.files and ck["X"].shape == X.shape and np.array_equal(ck["X"], X)
            same_fp = "fingerprint" in ck.files and str(ck["fingerprint"]) == str(fingerprint)
            if same_rows and same_X and same_fp:
                attr, done = ck["attr"], ck["done"]
                if log:
                    log(f"resumed {int(done.sum())}/{n} rows from {path.name}")
            elif log:
                log(f"ignoring stale checkpoint {path.name}")
    since_save = 0
    for i in range(n):
        if done[i]:
            continue
        attr[i] = explainer.attribute(X[i:i + 1], row_ids[i:i + 1])[0]
        done[i] = True
        since_save += 1
        if since_save >= every:
            _save_checkpoint(path, row_ids, X, attr, done, fingerprint)
            since_save = 0
            if log:
                log(f"checkpoint {int(done.sum())}/{n} rows -> {path.name}")
    _save_checkpoint(path, row_ids, X, attr, done, fingerprint)
    return check_attribution(attr, X)


def _save_checkpoint(path: Path, row_ids: np.ndarray, X: np.ndarray, attr: np.ndarray, done: np.ndarray, fingerprint: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, row_ids=row_ids, X=X, attr=attr, done=done, fingerprint=np.asarray(str(fingerprint)))
    tmp.replace(path)


def model_fingerprint(model_path: str | Path, cfg: dict[str, Any], method: str) -> str:
    """MD5 of the model file and the explainer settings (what a checkpoint was computed with)."""
    import hashlib
    import json

    h = hashlib.md5()
    with resolve(model_path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    settings = {"method": method, "settings": cfg["explainers"].get(method, {}), "seed": cfg.get("seed")}
    h.update(json.dumps(settings, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()
