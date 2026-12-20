import pandas as pd

from opssat_xai.stats.verdicts import (
    Verdict,
    absolute_stability_verdicts,
    add_verdicts,
    comparison_verdict,
    faithful_verdict,
    primary_metric_for,
    required_n,
    research_question_verdicts,
    stability_verdict,
)


def test_four_outcomes():
    assert comparison_verdict(0.08, 0.02, 0.14) == Verdict.BETTER
    assert comparison_verdict(-0.08, -0.14, -0.02) == Verdict.WORSE
    assert comparison_verdict(0.01, -0.03, 0.04) == Verdict.EQUIVALENT
    assert comparison_verdict(0.03, -0.02, 0.08) == Verdict.INCONCLUSIVE
    assert comparison_verdict(0.08, -0.01, 0.17) == Verdict.INCONCLUSIVE  # large difference, but the interval includes 0
    assert comparison_verdict(0.02, 0.005, 0.035) == Verdict.EQUIVALENT  # interval excludes 0, but the difference is too small
    assert comparison_verdict(float("nan"), 0.0, 0.1) == Verdict.INCONCLUSIVE


def test_faithful_requires_both_strategies():
    assert faithful_verdict({"R1": (0.1, 0.05, 0.15), "R2": (0.2, 0.1, 0.3)}) == "faithful"
    assert faithful_verdict({"R1": (0.1, 0.05, 0.15), "R2": (0.02, -0.01, 0.05)}) == "not_faithful"
    assert faithful_verdict({"R1": (0.1, 0.05, 0.15)}) == "inconclusive"


def test_required_n():
    assert required_n(0.2, 0.05) == 62  # (1.96 * 0.2 / 0.05)^2 = 61.5, rounded up
    assert required_n(0.0) is None and required_n(float("nan")) is None


def test_add_verdicts_and_rq():
    table = pd.DataFrame({
        "detector": ["d"] * 3, "metric": ["audc_rank"] * 3, "strategy": ["R1", "R2", "R1"], "direction": ["deletion"] * 3,
        "comparison": ["shap_vs_rnd", "shap_vs_rnd", "shap_vs_dev"],
        "mean_diff": [0.2, 0.2, 0.03], "ci_low": [0.1, 0.1, -0.02], "ci_high": [0.3, 0.3, 0.08], "sd_diff": [0.1, 0.1, 0.2],
    })
    out = add_verdicts(table)
    assert out["verdict"].tolist() == ["better", "better", "inconclusive"]
    assert out["required_n"].iloc[:2].isna().all() and out["required_n"].iloc[2] == 62
    rq = research_question_verdicts(out, pd.DataFrame(), margin=0.05)
    assert rq["detectors"]["d"]["Q1_faithful_vs_rnd_deletion"] == "faithful"
    assert rq["detectors"]["d"]["Q3a_vs_dev_faithfulness"]["R1/deletion"] == "inconclusive"


def test_margin_per_scale_and_primary_metric():
    # the same difference is "better" on the rank scale but "inconclusive" on the z scale
    table = pd.DataFrame({
        "detector": ["d", "d"], "metric": ["audc_rank", "audc_z"], "strategy": ["R1", "R1"], "direction": ["deletion"] * 2,
        "comparison": ["shap_vs_dev"] * 2, "mean_diff": [0.1, 0.1], "ci_low": [0.05, 0.05], "ci_high": [0.15, 0.15], "sd_diff": [0.1, 0.1],
    })
    out = add_verdicts(table, 0.05, {"audc_z": 0.25})
    assert out["margin"].tolist() == [0.05, 0.25]
    assert out["verdict"].tolist() == ["better", "equivalent"]
    assert primary_metric_for(0.55) == "audc_z" and primary_metric_for(0.003) == "audc_rank" and primary_metric_for(None) == "audc_rank"
    assert primary_metric_for(0.55, override="rank") == "audc_rank" and primary_metric_for(0.0, override="z") == "audc_z"
    rq = research_question_verdicts(out, pd.DataFrame(), margin=0.05, metric_by_detector={"d": "audc_z"}, margin_by_metric={"audc_z": 0.25})
    assert rq["detectors"]["d"]["primary_metric"] == "audc_z" and rq["detectors"]["d"]["margin"] == 0.25
    assert rq["detectors"]["d"]["Q3a_vs_dev_faithfulness"]["R1/deletion"] == "equivalent"


def test_absolute_stability_rule():
    assert stability_verdict((0.6, 0.8), (0.75, 0.9)) == "stable"
    assert stability_verdict((0.3, 0.45), (0.75, 0.9)) == "unstable"   # Jaccard interval fully below 0.5
    assert stability_verdict((0.6, 0.8), (0.5, 0.65)) == "unstable"    # Spearman interval fully below 0.7
    assert stability_verdict((0.45, 0.6), (0.75, 0.9)) == "inconclusive"
    assert stability_verdict((float("nan"), 0.6), (0.75, 0.9)) == "inconclusive"
    summary = pd.DataFrame({
        "detector": ["d"] * 4, "explainer": ["shap", "shap", "dev", "dev"], "metric": ["jaccard3", "spearman"] * 2,
        "mean": [0.7, 0.8, 0.4, 0.8], "ci_low": [0.6, 0.75, 0.3, 0.75], "ci_high": [0.8, 0.85, 0.45, 0.85],
    })
    assert absolute_stability_verdicts(summary) == {"d": {"shap": "stable", "dev": "unstable"}}
