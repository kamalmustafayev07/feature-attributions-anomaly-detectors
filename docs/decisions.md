# Decisions log

Every deviation from the frozen design (execution plan of 2026-11-05, section 1.2) and every data-driven
decision is recorded here with the date, the numbers it rests on, the reason and who decided.

Entries of 2026-12-14 rest on a validation-only pilot (test split not scored). Their choices were delegated by the
authors to the AI assistant used on the project; the paper's AI-use disclosure must state this. An entry is
overturned by a later dated entry, never by editing it.

## Template

```
### YYYY-MM-DD — <short title>
- Decided by: <name>
- Context: <which checkpoint / script / table>
- Numbers: <the values the decision rests on, with the file they come from>
- Decision: <what changes, or "no change">
- Reason: <why>
- Affects: <configs / scripts / paper sections>
```

## Entries

### 2026-12-14 — #0 Dataset provenance verified (R4 closed)
- Decided by: AI assistant, delegated by K. Mustafayev and H. Babayev
- Context: `python -m opssat_xai.data.loader --verify`, Zenodo v2 files
- Numbers: dataset.csv MD5 5246fdc5e4630a4cecbf7fb6bc8b795e, segments.csv MD5 72f109630abb933a386106897a631188;
  2,123 rows; 1273/321 train, 416/113 test; header segment,anomaly,train,channel,sampling + 18 feature names;
  segments.csv header channel,timestamp,value,label,sampling,anomaly,segment,train
- Decision: no change; `sampling` unused; SMAP/MSL fallback not needed
- Reason: counts and names match Table 1
- Affects: configs/data.yaml, paper 4.1

### 2026-12-14 — #1 Score scale: rank saturates for three detectors; headline scale per detector, z margin 0.25 SD
- Decided by: AI assistant, delegated by K. Mustafayev and H. Babayev
- Context: R3 trigger, validation TPs with rank score == 1.0
- Numbers: iforest 0.3%, ocsvm 55%, knn 56%, autoencoder 67% (switch rule: > 50%)
- Decision: headline AUDC on rank for iforest, on z for ocsvm/knn/autoencoder (pinned in
  `faithfulness.normalization.primary_per_detector`); the other scale in the appendix; margin 0.05 on rank
  (frozen), 0.25 validation-nominal SD on z (`stats.equivalence_margin_z`); Q1 (SHAP vs RND) uses no margin
- Reason: frozen switch rule fired; the z margin was never specified and must be fixed before test results
- Affects: configs/base.yaml, configs/faithfulness.yaml, scripts/run_stats.py, src/opssat_xai/stats/verdicts.py, paper 4, 5

### 2026-12-14 — #2 Isolation Forest stays; 5%-FPR operating point reported for every detector
- Decided by: AI assistant, delegated by K. Mustafayev and H. Babayev
- Context: R1 go/no-go, validation set, chance = 0.558
- Numbers: validation PR-AUC [95% CI] iforest 0.743 [0.689, 0.796], ocsvm 0.961 [0.947, 0.974] (nu 0.1, gamma 0.5),
  knn 0.952 [0.936, 0.966], autoencoder 0.921 [0.901, 0.939]; validation FPR at max-F1: iforest 0.63, ocsvm 0.15,
  knn 0.18, autoencoder 0.14
- Decision: R1 mitigation not triggered; max-F1 stays the primary threshold; test metrics also written at the
  validation 5%-FPR threshold (`<det>_test_metrics_fpr05.json`); TP subsets keep the max-F1 definition
- Reason: max-F1 on a 56%-anomaly validation set makes the IF flag most nominals; a second pre-specified operating
  point shows this without changing the frozen rule
- Affects: scripts/run_detection.py, paper 5 detection table, L4

### 2026-12-14 — #3 Ablation B: whole length/duration family
- Decided by: AI assistant, delegated by K. Mustafayev and H. Babayev
- Context: R5, Task 5; Spearman on 1,019 train nominals
- Numbers: duration–len_weighted 1.000, len–diff_peaks 0.878, len–len_weighted 0.712, gaps_squared–len_weighted 0.573;
  groups at |rho| >= 0.8: {var, std, var_div_duration, var_div_len, diff_var, diff2_var}, {duration, len_weighted},
  {len, diff_peaks, diff2_peaks}; validation PR-AUC after ablation A: iforest 0.727, ocsvm 0.934, knn 0.927, ae 0.882
- Decision: keep ablation A; add ablation B = exclude {len, duration, gaps_squared, len_weighted, var_div_len,
  var_div_duration}; "robust to length features" only if it holds in B
- Reason: ablation A leaves a perfect proxy of duration
- Affects: configs/ablation_B.yaml, scripts/run_robustness.py, paper 4.2, 5

### 2026-12-14 — #4 Absolute "stable" rule for Q2
- Decided by: AI assistant, delegated by K. Mustafayev and H. Babayev
- Context: Q2 had no absolute answer in verdicts.json (frozen rules only compare SHAP with DEV/RND)
- Numbers: none (definition fixed before any stability result)
- Decision: stable if the mean top-3 Jaccard CI lies above 0.5 and the mean Spearman CI above 0.7; unstable if either
  CI lies entirely below; else inconclusive; applied to SHAP, DEV and RND (`stats.stability_bounds`)
- Reason: the proposal promises an answer to Q2 itself
- Affects: src/opssat_xai/stats/verdicts.py, scripts/run_stats.py, paper 5.1

### 2026-12-14 — #5 Autoencoder explained with KernelSHAP; GradientSHAP removed
- Decided by: AI assistant, delegated by K. Mustafayev and H. Babayev
- Context: Task 3 ("sampling based SHAP for all other models")
- Numbers: 20 validation TPs, GradientSHAP vs KernelSHAP per-row Spearman median 0.908, min 0.794; KernelSHAP cost
  autoencoder 0.04 s/row, knn 0.13 s/row, ocsvm 2.34 s/row (stability stage ~2 h, below the R2 trigger)
- Decision: autoencoder -> shap_kernel; GradientSHAP module, config, test and comparison removed
- Reason: matches the proposal; one explainer family for all non-tree detectors
- Affects: configs/explainers.yaml, src/opssat_xai/explainers/, scripts/run_attributions.py, paper 4.2

### 2026-12-14 — #6 Plain autoencoder, not VAE
- Decided by: AI assistant, delegated by K. Mustafayev and H. Babayev
- Context: Task 2 says "small VAE", goals and Task 5 say "small autoencoders"
- Numbers: validation PR-AUC 0.921 [0.901, 0.939] with the 18-8-4-8-18 MLP
- Decision: keep the deterministic autoencoder (reconstruction MSE)
- Reason: optional detector; a stochastic score complicates faithfulness and stability tests
- Affects: paper 4.2 wording

### 2026-12-14 — #7 Chance rule covers worse than chance
- Decided by: AI assistant, delegated by K. Mustafayev and H. Babayev
- Context: `at_chance()` implemented "CI contains the anomaly rate" literally
- Numbers: not triggered (all CIs above 0.558)
- Decision: at chance unless `ci_low > chance`
- Reason: L4 ("does not clearly surpass a random scorer")
- Affects: src/opssat_xai/detectors/metrics.py, tests/test_detectors.py

### 2026-12-14 — #8 Tooling fixes
- Decided by: AI assistant, delegated by K. Mustafayev and H. Babayev
- Context: review before the first real run
- Decision:
  1. KernelSHAP checkpoints store X and a model fingerprint and are ignored on mismatch; `--force` deletes them
     (a checkpoint of one fitted model was previously reused for another with the same row ids)
  2. `compare_results.py` ignores timing/memory columns; 1e-3 tolerance for stats/, robustness/, tables/
     (two identical runs differed by 0.496 s in runtime/summary.csv)
  3. Dockerfile copies tests/ and installs the dev group; uv image tag 0.12.21 = version used for uv.lock;
     image build still unverified
  4. `CHECKSUMS.txt` per run (SHA-256; `scripts/checksum_results.py --verify`) for R9
  5. tracemalloc peak per timed block (`python_peak_bytes`) next to the process peak RSS; torch tensors are not
     traced, so the autoencoder fit is covered by RSS only
  6. validation score-distribution figure per detector (`figures/<run>/score_distributions_validation.png`)
  7. `test_chance_pr_auc` in detection/summary.csv; `make_tables` runs as the last stage of `run_all.py`;
     faithfulness curves on both scales
- Affects: src/opssat_xai/explainers/base.py, scripts/, Dockerfile, README.md

## Open
- sigma = 0.05 is in standardized units; on validation anomalies |z| reaches 80 (kurtosis), 617 (diff2_var),
  56 (diff_var). No change (frozen); state in limitations; optional extra noise levels 0.1, 0.2 if time permits.
