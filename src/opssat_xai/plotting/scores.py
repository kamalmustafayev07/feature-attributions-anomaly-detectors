"""Validation score distributions per detector: nominal vs anomaly histograms, both thresholds, rank saturation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from opssat_xai.io import resolve
from opssat_xai.plotting import style_axes

NOMINAL_COLOR = "#7a7a76"
ANOMALY_COLOR = "#eb6834"


def plot_score_distributions(panels: list[dict[str, Any]], out_path: str | Path, bins: int = 40) -> Path:
    """One panel per entry of ``panels`` (keys: detector, val_nominal_scores, val_anomaly_scores, threshold, threshold_fpr)."""
    n = max(1, len(panels))
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 3.4), squeeze=False)
    for ax, p in zip(axes[0], panels):
        nom = np.asarray(p["val_nominal_scores"], dtype=np.float64)
        ano = np.asarray(p["val_anomaly_scores"], dtype=np.float64)
        edges = np.histogram_bin_edges(np.concatenate([nom, ano]), bins=bins)
        ax.hist(nom, bins=edges, density=True, alpha=0.55, color=NOMINAL_COLOR, label=f"validation nominal (n={nom.size})")
        ax.hist(ano, bins=edges, density=True, alpha=0.55, color=ANOMALY_COLOR, label=f"validation anomaly (n={ano.size})")
        ax.axvline(float(p["threshold"]), color="#1a1a19", linewidth=1.2, label="max-F1 threshold")
        if p.get("threshold_fpr") is not None:
            ax.axvline(float(p["threshold_fpr"]), color="#1a1a19", linewidth=1.0, linestyle="--", label=p.get("fpr_label", "5%-FPR threshold"))
        saturation = float(np.mean(ano > nom.max())) if ano.size else float("nan")
        ax.set_title(f"{p['detector']} · {100 * saturation:.0f}% anomalies above max nominal", fontsize=9)
        ax.set_xlabel("raw anomaly score (higher = more anomalous)")
        style_axes(ax)
    axes[0][0].set_ylabel("density")
    axes[0][-1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    out = resolve(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
