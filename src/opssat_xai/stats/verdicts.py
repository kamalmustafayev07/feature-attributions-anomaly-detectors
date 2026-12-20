"""Our decision rules for Q1 to Q3. They turn the numbers from paired.py into clear verdicts.

Q1: SHAP is faithful if it beats RND in deletion with both R1 and R2.
Q2: an explainer is stable if its top features and its full ranking stay similar enough.
Q3: SHAP is better than DEV, worse or equivalent, depending on our margin.
If the data cannot settle it, we call the result inconclusive.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd


class Verdict(str, Enum):
    """Possible results when SHAP is compared with another explainer."""

    BETTER = "better"
    WORSE = "worse"
    EQUIVALENT = "equivalent"
    INCONCLUSIVE = "inconclusive"


def comparison_verdict(mean_diff: float, ci_low: float, ci_high: float, margin: float = 0.05) -> Verdict:
    """Decide whether SHAP is better, worse or equivalent, or whether the result is inconclusive."""
    if not all(np.isfinite([mean_diff, ci_low, ci_high])):
        return Verdict.INCONCLUSIVE
    if mean_diff >= margin and ci_low > 0:
        return Verdict.BETTER
    if mean_diff <= -margin and ci_high < 0:
        return Verdict.WORSE
    if ci_low > -margin and ci_high < margin:
        return Verdict.EQUIVALENT
    return Verdict.INCONCLUSIVE


def beats_floor(mean_diff: float, ci_low: float) -> bool:
    """True if SHAP is better and the confidence interval is above 0."""
    return bool(np.isfinite(mean_diff) and np.isfinite(ci_low) and mean_diff > 0 and ci_low > 0)


def faithful_verdict(by_strategy: dict[str, tuple[float, float, float]]) -> str:
    """SHAP is faithful only if it beats RND with both R1 and R2."""
    if not {"R1", "R2"} <= set(by_strategy):
        return "inconclusive"
    return "faithful" if all(beats_floor(by_strategy[s][0], by_strategy[s][1]) for s in ("R1", "R2")) else "not_faithful"


def required_n(sd: float, half_width: float = 0.05, z: float = 1.959964) -> int | None:
    """Number of anomalies needed for a clear answer, based on how much the differences vary."""
    if sd is None or not np.isfinite(sd) or sd <= 0 or half_width <= 0:
        return None
    return int(math.ceil((z * sd / half_width) ** 2))


def margin_for(metric: str, margin: float, margin_by_metric: dict[str, float] | None = None) -> float:
    """Margin for one measure. The z scale has its own."""
    if margin_by_metric and metric in margin_by_metric:
        return float(margin_by_metric[metric])
    return float(margin)


def add_verdicts(table: pd.DataFrame, margin: float = 0.05, margin_by_metric: dict[str, float] | None = None) -> pd.DataFrame:
    """Add the margin, the verdict and the required number of anomalies to a comparison table."""
    out = table.copy()
    if not len(out):
        out["margin"] = []
        out["verdict"] = []
        out["required_n"] = []
        return out
    metrics = out["metric"] if "metric" in out.columns else pd.Series([""] * len(out), index=out.index)
    out["margin"] = [margin_for(str(m), margin, margin_by_metric) for m in metrics]
    out["verdict"] = [comparison_verdict(m, lo, hi, mg).value for m, lo, hi, mg in zip(out["mean_diff"], out["ci_low"], out["ci_high"], out["margin"])]
    out["required_n"] = [required_n(sd, mg) if v == Verdict.INCONCLUSIVE.value else None
                         for sd, v, mg in zip(out["sd_diff"], out["verdict"], out["margin"])]
    return out


def primary_metric_for(saturation_fraction: float | None, switch_fraction: float = 0.5, override: str | None = None) -> str:
    """Choose the rank or z scale for a detector. The config can also set it directly."""
    if override in ("rank", "z"):
        return f"audc_{override}"
    if saturation_fraction is not None and np.isfinite(saturation_fraction) and saturation_fraction > switch_fraction:
        return "audc_z"
    return "audc_rank"


def stability_verdict(
    jaccard_ci: tuple[float, float], spearman_ci: tuple[float, float], jaccard_bound: float = 0.5, spearman_bound: float = 0.7
) -> str:
    """Stable if both intervals are above their limits, unstable if one is fully below, otherwise inconclusive."""
    j_lo, j_hi = jaccard_ci
    s_lo, s_hi = spearman_ci
    if not all(np.isfinite([j_lo, j_hi, s_lo, s_hi])):
        return "inconclusive"
    if j_lo > jaccard_bound and s_lo > spearman_bound:
        return "stable"
    if j_hi < jaccard_bound or s_hi < spearman_bound:
        return "unstable"
    return "inconclusive"


def absolute_stability_verdicts(
    stability_summary: pd.DataFrame, bounds: dict[str, float] | None = None, explainers: tuple[str, ...] = ("shap", "dev", "rnd")
) -> dict[str, dict[str, str]]:
    """Stability verdict for every detector and explainer."""
    b = {"jaccard3": 0.5, "spearman": 0.7, **(bounds or {})}
    out: dict[str, dict[str, str]] = {}
    if not len(stability_summary):
        return out
    for detector, g in stability_summary.groupby("detector", sort=True):
        out[str(detector)] = {}
        for explainer in explainers:
            e = g[g["explainer"] == explainer]
            if not len(e):
                continue

            def ci(metric: str) -> tuple[float, float]:
                r = e[e["metric"] == metric]
                return (float(r["ci_low"].iloc[0]), float(r["ci_high"].iloc[0])) if len(r) else (float("nan"), float("nan"))

            out[str(detector)][explainer] = stability_verdict(ci("jaccard3"), ci("spearman"), b["jaccard3"], b["spearman"])
    return out


def research_question_verdicts(
    faith: pd.DataFrame,
    stab: pd.DataFrame,
    margin: float = 0.05,
    metric: str = "audc_rank",
    metric_by_detector: dict[str, str] | None = None,
    margin_by_metric: dict[str, float] | None = None,
    stability_absolute: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Collect the answers to Q1, Q2 and Q3 for each detector."""
    out: dict[str, Any] = {"metric": metric, "margin": margin, "margin_by_metric": margin_by_metric or {},
                           "metric_by_detector": metric_by_detector or {}, "detectors": {}}
    for detector in sorted(set(faith.get("detector", pd.Series(dtype=str))) | set(stab.get("detector", pd.Series(dtype=str)))):
        det_metric = (metric_by_detector or {}).get(detector, metric)
        det_margin = margin_for(det_metric, margin, margin_by_metric)
        f = faith[(faith["detector"] == detector) & (faith["metric"] == det_metric)] if len(faith) else faith
        entry: dict[str, Any] = {"primary_metric": det_metric, "margin": det_margin}
        rnd_del = f[(f["comparison"] == "shap_vs_rnd") & (f["direction"] == "deletion")] if len(f) else f
        by_strategy = {r["strategy"]: (r["mean_diff"], r["ci_low"], r["ci_high"]) for _, r in rnd_del.iterrows()}
        entry["Q1_faithful_vs_rnd_deletion"] = faithful_verdict(by_strategy)
        dev = f[f["comparison"] == "shap_vs_dev"] if len(f) else f
        entry["Q3a_vs_dev_faithfulness"] = {
            f"{r['strategy']}/{r['direction']}": comparison_verdict(r["mean_diff"], r["ci_low"], r["ci_high"], det_margin).value
            for _, r in dev.iterrows()
        }
        if stability_absolute is not None:
            entry["Q2_stable_absolute"] = stability_absolute.get(detector, {})
        s = stab[stab["detector"] == detector] if len(stab) else stab
        entry["Q3b_stability_vs_baselines"] = {
            f"{r['metric']}/{r['comparison']}": comparison_verdict(r["mean_diff"], r["ci_low"], r["ci_high"], margin).value
            for _, r in s.iterrows()
        }
        out["detectors"][detector] = entry
    return out
