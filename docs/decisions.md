# Decisions

Short notes on what we decided during the project and why.

**Data.** Downloaded OPSSAT-AD v2 from Zenodo. MD5 matches, 2,123 rows, 18 features, counts match Table 1 (1273/321 train, 416/113 test). Split: 1019 train nominals, 575 validation (254 nominal + 321 anomalous), 529 test. Validation chance level is 0.558. No problem with the data, so R4 is closed.

**Detectors.** Trained all four detectors. Validation PR-AUC: Isolation Forest 0.743, One-Class SVM 0.961, kNN 0.952, autoencoder 0.921. All are above chance (0.558), so Isolation Forest stays (R1 not triggered). As in the proposal, only Isolation Forest and One-Class SVM go into the explanation experiments; kNN and the autoencoder are optional for Task 5.

**Pilot run.** The four-detector detection pilot is kept as its own run (`results/pilot/`, same seed, numbers reproduced exactly), so the main results can be produced by one `run_all.py` command for Isolation Forest and One-Class SVM only.

We set the main design ourselves in the proposal: the two detectors to explain, SHAP against DEV and RND, two replacement strategies, 30 noisy copies, the 0.05 margin and the ablation without length features. An AI assistant suggested most of the choices below, which fill in details the proposal left open, and we agreed to them. They were made before we had any explanation results on the test set. Only the extension came later: we approved it after we had seen the main results.

**SHAP cost (R2).** On 10 test rows, KernelSHAP takes 2.85 s/row for One-Class SVM (kNN 0.70, autoencoder 0.46); TreeSHAP for Isolation Forest takes 0.003 s/row. The main plan (about 170 rows to explain plus about 3,000 noisy copies) needs about 2.5 hours, well under one laptop-day. R2 not triggered: we keep 30 noisy copies. The two ablation runs use 15 copies (proposal fallback value), since they are robustness checks.

**Which score is explained.** SHAP explains each detector's raw anomaly score, oriented so that higher means more anomalous (for Isolation Forest the TreeSHAP values of the path length are negated). Positive attribution = pushes the score towards "anomaly". Rankings use the signed attributions.

**Score scale (R3).** Share of validation true positives whose rank-normalised score is exactly 1.0: Isolation Forest 0.3%, One-Class SVM 55%, kNN 56%, autoencoder 67%. Our rule (switch at more than 50%) fires for One-Class SVM, so its headline faithfulness results use the z-scale; Isolation Forest stays on the rank scale. Both scales are reported for both detectors.

**Margin on the z-scale.** The proposal fixes a 0.05 margin on the rank scale only. For z-scores we use 0.25 validation-nominal standard deviations, fixed now before seeing results.

**When is SHAP "stable" (Q2).** The proposal asks whether SHAP is stable but gives no cut-off. We call an explainer stable if the 95% CI of the mean top-3 Jaccard lies above 0.5 and the CI of the mean Spearman correlation lies above 0.7; unstable if either CI lies entirely below; otherwise inconclusive.

**Length/duration ablation (R5).** Ablation A removes len, duration and gaps_squared, as in the proposal. On the 1,019 training nominals, duration and len_weighted have Spearman 0.9998, and len correlates 0.88 to 0.91 with diff_peaks and diff2_peaks, so ablation A leaves an almost exact copy of duration in the data. We therefore also run ablation B, which additionally removes len_weighted, var_div_len and var_div_duration. A result is called robust to the length features only if it holds in both.

**Extension to kNN and autoencoder.** After the main and ablation runs finished, we also explained the two optional detectors (kNN, autoencoder) to see whether the main findings carry over to other good detectors. Same settings as main (18 features, 30 copies, z headline as decided by the saturation rule), but as a separate run (configs/extension.yaml, results/extension) so the Holm correction and all main numbers stay unchanged.
