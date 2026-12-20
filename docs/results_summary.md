# Results summary

The main results of our four runs in one place. The full result files are not in the repository because they are large, but `scripts/run_all.py` creates them again. All numbers here come directly from `results/<run>/detection/summary.csv` and `results/<run>/stats/`.

**What this shows?** Values in brackets are 95% bootstrap confidence intervals. Differences are paired per segment, and a positive difference always favours SHAP. The results cover the true positives, that is, the test anomalies that the detector found. DEV is the deviation ranking and RND the random ranking. R1 replaces a feature by the nominal median, R2 by random nominal values. The verdicts use a margin of 0.05 (rank scale and stability) or 0.25 (z scale).

## Detection on the test set

A random detector would reach a PR-AUC of 0.214. TP and FP are the true and false alarms at the main threshold, and in brackets at the stricter one.

| Run | Detector | PR-AUC | ROC-AUC | F1 | TP | FP |
|---|---|---|---|---|---|---|
| Main run | Isolation Forest | 0.414 [0.330, 0.506] | 0.714 | 0.419 | 104 (21) | 280 (26) |
| Main run | One-Class SVM | 0.903 [0.859, 0.938] | 0.959 | 0.745 | 102 (89) | 59 (17) |
| Ablation A | Isolation Forest | 0.397 [0.314, 0.493] | 0.676 | 0.380 | 113 (27) | 368 (23) |
| Ablation A | One-Class SVM | 0.856 [0.799, 0.903] | 0.906 | 0.733 | 99 (80) | 58 (20) |
| Ablation B | Isolation Forest | 0.448 [0.360, 0.541] | 0.692 | 0.396 | 101 (29) | 296 (20) |
| Ablation B | One-Class SVM | 0.837 [0.780, 0.887] | 0.894 | 0.717 | 95 (75) | 57 (18) |
| Extension (exploratory) | kNN | 0.869 [0.815, 0.912] | 0.940 | 0.699 | 100 (82) | 73 (18) |
| Extension (exploratory) | Autoencoder | 0.803 [0.734, 0.858] | 0.892 | 0.622 | 84 (73) | 73 (26) |

## Verdicts

| Run | Detector | Q1: is SHAP faithful? | Q2: is SHAP stable? | Q3: SHAP vs DEV, deletion (R1 / R2) | Q3: SHAP vs DEV, insertion (R1 / R2) |
|---|---|---|---|---|---|
| Main run | Isolation Forest | faithful | stable | better / better | equivalent / inconclusive |
| Main run | One-Class SVM | faithful | stable | equivalent / equivalent | equivalent / equivalent |
| Ablation A | Isolation Forest | faithful | stable | better / better | equivalent / better |
| Ablation A | One-Class SVM | faithful | stable | equivalent / equivalent | equivalent / equivalent |
| Ablation B | Isolation Forest | faithful | inconclusive | better / better | better / better |
| Ablation B | One-Class SVM | faithful | stable | equivalent / equivalent | equivalent / inconclusive |
| Extension (exploratory) | Autoencoder | faithful | stable | worse / worse | better / better |
| Extension (exploratory) | kNN | faithful | stable | equivalent / equivalent | equivalent / equivalent |

## Main run

18 features, 30 noisy copies.

### Faithfulness (AUDC)

Lower is better for deletion, higher for insertion. The main scale of each detector is marked with *.

| Detector | Scale | Test | SHAP | DEV | RND | SHAP vs RND | SHAP vs DEV | p (Holm) | Cliff's delta | Verdict vs DEV |
|---|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | rank* | deletion, R1 | 0.207 | 0.302 | 0.515 | 0.308 [0.293, 0.325] | 0.095 [0.085, 0.105] | <0.001 | 0.459 | better |
| Isolation Forest | rank* | deletion, R2 | 0.570 | 0.648 | 0.777 | 0.208 [0.197, 0.218] | 0.079 [0.070, 0.087] | <0.001 | 0.572 | better |
| Isolation Forest | rank* | insertion, R1 | 0.711 | 0.675 | 0.513 | 0.198 [0.189, 0.207] | 0.036 [0.029, 0.044] | <0.001 | 0.096 | equivalent |
| Isolation Forest | rank* | insertion, R2 | 0.891 | 0.847 | 0.774 | 0.116 [0.110, 0.123] | 0.044 [0.036, 0.052] | <0.001 | 0.174 | inconclusive |
| Isolation Forest | z | deletion, R1 | -0.759 | -0.597 | 0.062 | 0.821 [0.743, 0.900] | 0.162 [0.142, 0.183] | <0.001 | 0.329 | equivalent |
| Isolation Forest | z | deletion, R2 | 0.047 | 0.338 | 0.950 | 0.903 [0.835, 0.972] | 0.291 [0.265, 0.316] | <0.001 | 0.546 | better |
| Isolation Forest | z | insertion, R1 | 0.779 | 0.652 | 0.050 | 0.729 [0.667, 0.796] | 0.127 [0.112, 0.144] | <0.001 | 0.090 | equivalent |
| Isolation Forest | z | insertion, R2 | 1.707 | 1.451 | 0.933 | 0.774 [0.719, 0.829] | 0.256 [0.230, 0.283] | <0.001 | 0.171 | better |
| One-Class SVM | z* | deletion, R1 | 0.604 | 0.787 | 3.048 | 2.444 [2.312, 2.569] | 0.183 [0.124, 0.241] | <0.001 | 0.164 | equivalent |
| One-Class SVM | z* | deletion, R2 | 3.687 | 3.778 | 4.431 | 0.744 [0.692, 0.793] | 0.092 [0.067, 0.116] | <0.001 | 0.155 | equivalent |
| One-Class SVM | z* | insertion, R1 | 4.046 | 4.002 | 3.051 | 0.995 [0.879, 1.105] | 0.044 [0.019, 0.074] | 0.842 | -0.107 | equivalent |
| One-Class SVM | z* | insertion, R2 | 4.578 | 4.537 | 4.430 | 0.148 [0.116, 0.181] | 0.041 [0.022, 0.062] | <0.001 | 0.042 | equivalent |
| One-Class SVM | rank | deletion, R1 | 0.524 | 0.607 | 0.849 | 0.325 [0.302, 0.349] | 0.083 [0.054, 0.115] | <0.001 | 0.292 | better |
| One-Class SVM | rank | deletion, R2 | 0.972 | 0.973 | 0.985 | 0.014 [0.012, 0.015] | 0.001 [0.001, 0.002] | <0.001 | 0.112 | equivalent |
| One-Class SVM | rank | insertion, R1 | 0.958 | 0.954 | 0.849 | 0.109 [0.100, 0.119] | 0.004 [0.001, 0.007] | 0.178 | -0.045 | equivalent |
| One-Class SVM | rank | insertion, R2 | 0.991 | 0.990 | 0.985 | 0.006 [0.005, 0.007] | 0.000 [0.000, 0.001] | 0.178 | -0.066 | equivalent |

### Stability

| Detector | Measure | SHAP | DEV | RND | SHAP vs DEV | p (Holm) | Cliff's delta | Verdict vs DEV |
|---|---|---|---|---|---|---|---|---|
| Isolation Forest | Jaccard, top 3 | 0.915 [0.885, 0.941] | 0.942 | 0.102 | -0.027 [-0.054, -0.001] | 0.060 | -0.071 | inconclusive |
| Isolation Forest | Jaccard, top 5 | 0.821 [0.783, 0.853] | 0.890 | 0.171 | -0.069 [-0.099, -0.040] | <0.001 | -0.154 | worse |
| Isolation Forest | Spearman | 0.763 [0.734, 0.792] | 0.967 | 0.001 | -0.204 [-0.230, -0.178] | <0.001 | -0.740 | worse |
| Isolation Forest | Relative L2 (lower is better) | 0.218 [0.190, 0.246] | 0.030 | 0.731 | -0.188 [-0.214, -0.164] | <0.001 | -0.901 | worse |
| One-Class SVM | Jaccard, top 3 | 0.836 [0.800, 0.874] | 0.944 | 0.101 | -0.108 [-0.147, -0.070] | <0.001 | -0.373 | worse |
| One-Class SVM | Jaccard, top 5 | 0.809 [0.780, 0.839] | 0.890 | 0.171 | -0.082 [-0.109, -0.053] | <0.001 | -0.321 | worse |
| One-Class SVM | Spearman | 0.817 [0.803, 0.830] | 0.967 | -0.001 | -0.150 [-0.163, -0.137] | <0.001 | -0.986 | worse |
| One-Class SVM | Relative L2 (lower is better) | 0.162 [0.150, 0.174] | 0.029 | 0.732 | -0.133 [-0.145, -0.122] | <0.001 | -0.970 | worse |

## Ablation A

15 features, without len, duration and gaps_squared, 15 noisy copies.

### Faithfulness (AUDC)

Lower is better for deletion, higher for insertion. The main scale of each detector is marked with *.

| Detector | Scale | Test | SHAP | DEV | RND | SHAP vs RND | SHAP vs DEV | p (Holm) | Cliff's delta | Verdict vs DEV |
|---|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | rank* | deletion, R1 | 0.180 | 0.281 | 0.460 | 0.281 [0.261, 0.300] | 0.101 [0.091, 0.111] | <0.001 | 0.444 | better |
| Isolation Forest | rank* | deletion, R2 | 0.555 | 0.647 | 0.747 | 0.192 [0.181, 0.203] | 0.092 [0.083, 0.101] | <0.001 | 0.571 | better |
| Isolation Forest | rank* | insertion, R1 | 0.640 | 0.601 | 0.455 | 0.185 [0.173, 0.197] | 0.039 [0.032, 0.047] | <0.001 | 0.082 | equivalent |
| Isolation Forest | rank* | insertion, R2 | 0.857 | 0.798 | 0.744 | 0.113 [0.106, 0.120] | 0.059 [0.049, 0.069] | <0.001 | 0.178 | better |
| Isolation Forest | z | deletion, R1 | -0.777 | -0.630 | -0.068 | 0.709 [0.629, 0.790] | 0.147 [0.127, 0.168] | <0.001 | 0.302 | equivalent |
| Isolation Forest | z | deletion, R2 | 0.018 | 0.332 | 0.835 | 0.818 [0.753, 0.880] | 0.314 [0.285, 0.342] | <0.001 | 0.568 | better |
| Isolation Forest | z | insertion, R1 | 0.563 | 0.435 | -0.083 | 0.647 [0.572, 0.717] | 0.128 [0.112, 0.144] | <0.001 | 0.083 | equivalent |
| Isolation Forest | z | insertion, R2 | 1.520 | 1.228 | 0.821 | 0.699 [0.643, 0.753] | 0.292 [0.262, 0.321] | <0.001 | 0.178 | better |
| One-Class SVM | z* | deletion, R1 | 0.117 | 0.264 | 2.535 | 2.418 [2.242, 2.588] | 0.147 [0.100, 0.193] | <0.001 | 0.128 | equivalent |
| One-Class SVM | z* | deletion, R2 | 3.125 | 3.243 | 4.222 | 1.097 [1.004, 1.185] | 0.117 [0.080, 0.156] | <0.001 | 0.215 | equivalent |
| One-Class SVM | z* | insertion, R1 | 3.916 | 3.829 | 2.493 | 1.422 [1.290, 1.550] | 0.087 [0.053, 0.128] | 0.030 | -0.048 | equivalent |
| One-Class SVM | z* | insertion, R2 | 4.604 | 4.499 | 4.211 | 0.393 [0.347, 0.437] | 0.105 [0.068, 0.144] | <0.001 | 0.037 | equivalent |
| One-Class SVM | rank | deletion, R1 | 0.348 | 0.424 | 0.761 | 0.413 [0.390, 0.435] | 0.076 [0.047, 0.106] | <0.001 | 0.205 | better |
| One-Class SVM | rank | deletion, R2 | 0.960 | 0.962 | 0.982 | 0.021 [0.019, 0.024] | 0.002 [0.000, 0.003] | 0.002 | 0.105 | equivalent |
| One-Class SVM | rank | insertion, R1 | 0.945 | 0.926 | 0.756 | 0.188 [0.168, 0.209] | 0.019 [0.006, 0.033] | <0.001 | -0.004 | equivalent |
| One-Class SVM | rank | insertion, R2 | 0.989 | 0.987 | 0.981 | 0.008 [0.007, 0.009] | 0.002 [0.001, 0.003] | <0.001 | 0.067 | equivalent |

### Stability

| Detector | Measure | SHAP | DEV | RND | SHAP vs DEV | p (Holm) | Cliff's delta | Verdict vs DEV |
|---|---|---|---|---|---|---|---|---|
| Isolation Forest | Jaccard, top 3 | 0.831 [0.786, 0.871] | 0.892 | 0.132 | -0.062 [-0.094, -0.030] | 0.001 | -0.079 | worse |
| Isolation Forest | Jaccard, top 5 | 0.710 [0.670, 0.751] | 0.848 | 0.216 | -0.138 [-0.165, -0.109] | <0.001 | -0.367 | worse |
| Isolation Forest | Spearman | 0.739 [0.709, 0.770] | 0.960 | 0.003 | -0.221 [-0.250, -0.193] | <0.001 | -0.690 | worse |
| Isolation Forest | Relative L2 (lower is better) | 0.246 [0.213, 0.282] | 0.038 | 0.734 | -0.208 [-0.237, -0.180] | <0.001 | -0.851 | worse |
| One-Class SVM | Jaccard, top 3 | 0.889 [0.859, 0.917] | 0.922 | 0.132 | -0.033 [-0.062, -0.005] | 0.049 | -0.146 | inconclusive |
| One-Class SVM | Jaccard, top 5 | 0.829 [0.805, 0.853] | 0.858 | 0.217 | -0.029 [-0.055, -0.004] | 0.049 | -0.129 | inconclusive |
| One-Class SVM | Spearman | 0.902 [0.891, 0.913] | 0.962 | 0.005 | -0.059 [-0.071, -0.048] | <0.001 | -0.790 | worse |
| One-Class SVM | Relative L2 (lower is better) | 0.081 [0.072, 0.091] | 0.030 | 0.734 | -0.051 [-0.058, -0.044] | <0.001 | -0.668 | worse |

## Ablation B

12 features, also without len_weighted, var_div_len and var_div_duration, 15 noisy copies.

### Faithfulness (AUDC)

Lower is better for deletion, higher for insertion. The main scale of each detector is marked with *.

| Detector | Scale | Test | SHAP | DEV | RND | SHAP vs RND | SHAP vs DEV | p (Holm) | Cliff's delta | Verdict vs DEV |
|---|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | rank* | deletion, R1 | 0.238 | 0.364 | 0.526 | 0.288 [0.273, 0.304] | 0.126 [0.112, 0.141] | <0.001 | 0.510 | better |
| Isolation Forest | rank* | deletion, R2 | 0.588 | 0.693 | 0.787 | 0.199 [0.189, 0.209] | 0.106 [0.094, 0.118] | <0.001 | 0.548 | better |
| Isolation Forest | rank* | insertion, R1 | 0.711 | 0.653 | 0.522 | 0.189 [0.178, 0.199] | 0.058 [0.047, 0.070] | <0.001 | 0.135 | better |
| Isolation Forest | rank* | insertion, R2 | 0.889 | 0.829 | 0.786 | 0.103 [0.097, 0.110] | 0.060 [0.048, 0.073] | <0.001 | 0.194 | better |
| Isolation Forest | z | deletion, R1 | -0.656 | -0.431 | 0.169 | 0.825 [0.740, 0.915] | 0.225 [0.199, 0.250] | <0.001 | 0.369 | equivalent |
| Isolation Forest | z | deletion, R2 | 0.133 | 0.491 | 1.023 | 0.890 [0.819, 0.964] | 0.358 [0.324, 0.394] | <0.001 | 0.534 | better |
| Isolation Forest | z | insertion, R1 | 0.913 | 0.703 | 0.165 | 0.748 [0.674, 0.822] | 0.210 [0.181, 0.239] | <0.001 | 0.120 | equivalent |
| Isolation Forest | z | insertion, R2 | 1.798 | 1.461 | 1.023 | 0.776 [0.717, 0.830] | 0.337 [0.299, 0.377] | <0.001 | 0.194 | better |
| One-Class SVM | z* | deletion, R1 | 0.301 | 0.399 | 2.625 | 2.324 [2.116, 2.533] | 0.098 [0.044, 0.145] | <0.001 | 0.069 | equivalent |
| One-Class SVM | z* | deletion, R2 | 2.808 | 2.947 | 4.195 | 1.387 [1.255, 1.520] | 0.139 [0.087, 0.192] | <0.001 | 0.253 | equivalent |
| One-Class SVM | z* | insertion, R1 | 4.178 | 4.085 | 2.619 | 1.560 [1.382, 1.729] | 0.093 [0.046, 0.145] | 0.440 | -0.050 | equivalent |
| One-Class SVM | z* | insertion, R2 | 4.885 | 4.706 | 4.192 | 0.692 [0.616, 0.768] | 0.179 [0.110, 0.251] | <0.001 | 0.031 | inconclusive |
| One-Class SVM | rank | deletion, R1 | 0.432 | 0.508 | 0.760 | 0.328 [0.305, 0.350] | 0.076 [0.042, 0.108] | <0.001 | 0.242 | better |
| One-Class SVM | rank | deletion, R2 | 0.957 | 0.960 | 0.980 | 0.023 [0.019, 0.027] | 0.003 [0.001, 0.005] | <0.001 | 0.106 | equivalent |
| One-Class SVM | rank | insertion, R1 | 0.934 | 0.900 | 0.757 | 0.177 [0.162, 0.192] | 0.035 [0.017, 0.055] | <0.001 | 0.016 | inconclusive |
| One-Class SVM | rank | insertion, R2 | 0.990 | 0.985 | 0.980 | 0.009 [0.008, 0.010] | 0.005 [0.002, 0.007] | <0.001 | 0.027 | equivalent |

### Stability

| Detector | Measure | SHAP | DEV | RND | SHAP vs DEV | p (Holm) | Cliff's delta | Verdict vs DEV |
|---|---|---|---|---|---|---|---|---|
| Isolation Forest | Jaccard, top 3 | 0.828 [0.781, 0.877] | 0.911 | 0.163 | -0.082 [-0.124, -0.043] | <0.001 | -0.036 | worse |
| Isolation Forest | Jaccard, top 5 | 0.683 [0.635, 0.729] | 0.885 | 0.276 | -0.201 [-0.240, -0.162] | <0.001 | -0.426 | worse |
| Isolation Forest | Spearman | 0.737 [0.700, 0.774] | 0.967 | -0.008 | -0.230 [-0.264, -0.196] | <0.001 | -0.653 | worse |
| Isolation Forest | Relative L2 (lower is better) | 0.287 [0.248, 0.326] | 0.033 | 0.745 | -0.254 [-0.288, -0.219] | <0.001 | -0.869 | worse |
| One-Class SVM | Jaccard, top 3 | 0.851 [0.819, 0.882] | 0.915 | 0.161 | -0.064 [-0.090, -0.038] | <0.001 | -0.219 | worse |
| One-Class SVM | Jaccard, top 5 | 0.831 [0.810, 0.854] | 0.881 | 0.275 | -0.049 [-0.072, -0.026] | <0.001 | -0.266 | inconclusive |
| One-Class SVM | Spearman | 0.930 [0.923, 0.937] | 0.967 | -0.012 | -0.036 [-0.043, -0.029] | <0.001 | -0.641 | equivalent |
| One-Class SVM | Relative L2 (lower is better) | 0.089 [0.070, 0.110] | 0.029 | 0.747 | -0.059 [-0.075, -0.045] | <0.001 | -0.578 | worse |

## Extension (exploratory)

18 features, 30 noisy copies.

### Faithfulness (AUDC)

Lower is better for deletion, higher for insertion. The main scale of each detector is marked with *.

| Detector | Scale | Test | SHAP | DEV | RND | SHAP vs RND | SHAP vs DEV | p (Holm) | Cliff's delta | Verdict vs DEV |
|---|---|---|---|---|---|---|---|---|---|---|
| Autoencoder | z* | deletion, R1 | 7.745 | 5.886 | 112.732 | 104.988 [9.759, 290.277] | -1.859 [-4.952, -0.201] | <0.001 | -0.142 | worse |
| Autoencoder | z* | deletion, R2 | 8.054 | 6.247 | 112.905 | 104.852 [9.946, 290.290] | -1.807 [-4.889, -0.169] | <0.001 | -0.110 | worse |
| Autoencoder | z* | insertion, R1 | 225.422 | 204.596 | 103.815 | 121.607 [10.586, 336.632] | 20.826 [0.925, 59.099] | <0.001 | 0.132 | better |
| Autoencoder | z* | insertion, R2 | 225.137 | 204.618 | 104.003 | 121.135 [10.279, 334.754] | 20.519 [0.990, 57.903] | <0.001 | 0.163 | better |
| Autoencoder | rank | deletion, R1 | 0.744 | 0.547 | 0.832 | 0.088 [0.061, 0.115] | -0.197 [-0.229, -0.162] | <0.001 | -0.578 | worse |
| Autoencoder | rank | deletion, R2 | 0.941 | 0.928 | 0.977 | 0.036 [0.031, 0.042] | -0.013 [-0.017, -0.009] | <0.001 | -0.316 | equivalent |
| Autoencoder | rank | insertion, R1 | 0.966 | 0.966 | 0.833 | 0.134 [0.122, 0.146] | 0.000 [0.000, 0.002] | 0.421 | 0.003 | equivalent |
| Autoencoder | rank | insertion, R2 | 0.992 | 0.991 | 0.976 | 0.016 [0.014, 0.017] | 0.001 [0.000, 0.002] | 0.039 | -0.007 | equivalent |
| kNN | z* | deletion, R1 | 0.993 | 0.979 | 9.729 | 8.737 [4.390, 16.489] | -0.013 [-0.061, 0.029] | 0.325 | 0.047 | equivalent |
| kNN | z* | deletion, R2 | 2.203 | 2.219 | 10.564 | 8.361 [4.008, 15.955] | 0.016 [-0.014, 0.043] | 0.006 | 0.072 | equivalent |
| kNN | z* | insertion, R1 | 17.264 | 17.209 | 9.208 | 8.057 [3.890, 15.425] | 0.056 [0.026, 0.090] | 0.005 | 0.026 | equivalent |
| kNN | z* | insertion, R2 | 17.758 | 17.648 | 10.044 | 7.713 [3.575, 15.257] | 0.110 [0.085, 0.140] | <0.001 | 0.053 | equivalent |
| kNN | rank | deletion, R1 | 0.777 | 0.781 | 0.905 | 0.128 [0.116, 0.140] | 0.004 [-0.012, 0.019] | 0.402 | 0.101 | equivalent |
| kNN | rank | deletion, R2 | 0.964 | 0.966 | 0.982 | 0.018 [0.016, 0.020] | 0.002 [0.000, 0.003] | 0.153 | 0.039 | equivalent |
| kNN | rank | insertion, R1 | 0.969 | 0.967 | 0.906 | 0.063 [0.058, 0.068] | 0.002 [0.000, 0.004] | 0.244 | 0.014 | equivalent |
| kNN | rank | insertion, R2 | 0.990 | 0.989 | 0.982 | 0.008 [0.007, 0.009] | 0.001 [0.001, 0.001] | <0.001 | 0.025 | equivalent |

One segment with a z score of about 16,000 dominates the means of the autoencoder. The paper therefore also reports medians.

### Stability

| Detector | Measure | SHAP | DEV | RND | SHAP vs DEV | p (Holm) | Cliff's delta | Verdict vs DEV |
|---|---|---|---|---|---|---|---|---|
| Autoencoder | Jaccard, top 3 | 0.913 [0.880, 0.942] | 0.972 | 0.101 | -0.059 [-0.093, -0.024] | 0.004 | -0.304 | worse |
| Autoencoder | Jaccard, top 5 | 0.857 [0.831, 0.883] | 0.906 | 0.171 | -0.049 [-0.082, -0.018] | 0.034 | -0.234 | inconclusive |
| Autoencoder | Spearman | 0.962 [0.951, 0.972] | 0.968 | -0.002 | -0.005 [-0.019, 0.005] | 0.041 | 0.277 | equivalent |
| Autoencoder | Relative L2 (lower is better) | 0.025 [0.017, 0.034] | 0.018 | 0.732 | -0.007 [-0.013, -0.001] | 0.041 | 0.346 | equivalent |
| kNN | Jaccard, top 3 | 0.893 [0.865, 0.921] | 0.950 | 0.103 | -0.057 [-0.088, -0.026] | 0.004 | -0.219 | worse |
| kNN | Jaccard, top 5 | 0.802 [0.771, 0.831] | 0.896 | 0.171 | -0.094 [-0.123, -0.065] | <0.001 | -0.370 | worse |
| kNN | Spearman | 0.873 [0.858, 0.888] | 0.967 | 0.001 | -0.094 [-0.110, -0.078] | <0.001 | -0.952 | worse |
| kNN | Relative L2 (lower is better) | 0.059 [0.045, 0.074] | 0.027 | 0.731 | -0.032 [-0.043, -0.022] | <0.001 | -0.216 | equivalent |
