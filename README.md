# opssat-xai-faithfulness

Faithfulness and Stability of Feature Attributions for Lightweight Spacecraft Telemetry Anomaly Detectors (OPSSAT-AD).

## Purpose

This project tests whether SHAP explanations of lightweight anomaly detectors can be trusted. We train Isolation Forest and One-Class SVM on real satellite telemetry (OPSSAT-AD) and check whether the explanations are faithful and stable. We compare SHAP with a simple deviation ranking (DEV) and a random ranking (RND). kNN and a small autoencoder are included as an extension. Thresholds and settings are chosen on validation data only. Our decisions are in `docs/decisions.md`.

## Install

The project uses Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). We ran it on Windows and on Ubuntu.

Install uv once. On Windows:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

On Linux or macOS:

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, in the project folder:

```
uv sync --frozen
uv run pytest -q
```

The first command installs the exact package versions from `uv.lock`. The second one runs the tests, and all of them should pass. Everything runs on the CPU, so no GPU is needed.

## Data

Download both files of OPSSAT-AD **version 2** from <https://zenodo.org/records/15108715> into `data/raw/` (they are not redistributed here; license CC BY 4.0):

| File | MD5 |
|---|---|
| `data/raw/dataset.csv` | `5246fdc5e4630a4cecbf7fb6bc8b795e` |
| `data/raw/segments.csv` | `72f109630abb933a386106897a631188` (only used for example figures) |

To check that you have the right file, run:

```
uv run python -m opssat_xai.data.loader --verify
```

It checks the MD5, the 2,123 rows, the 18 features and the class counts.

Column names are in `configs/data.yaml`.

## Running

One command runs one complete experiment, from preparing the data to the final tables:

```
uv run python scripts/run_all.py --config configs/base.yaml
```

We made four runs. The times are from our laptop:

| Run | Config | What it does | Time |
|---|---|---|---|
| main | `configs/base.yaml` | Isolation Forest and One-Class SVM with all 18 features | about 3 h |
| ablation A | `configs/ablation_A.yaml` | without `len`, `duration` and `gaps_squared` | about 1 h 10 min |
| ablation B | `configs/ablation_B.yaml` | also without `len_weighted`, `var_div_len` and `var_div_duration` | about 50 min |
| extension | `configs/extension.yaml` | kNN and the autoencoder with all 18 features | about 55 min |

You can also run the steps one by one, in this order:

```
uv run python scripts/prepare_data.py --config configs/base.yaml
uv run python scripts/run_detection.py --config configs/base.yaml
uv run python scripts/run_attributions.py --config configs/base.yaml
uv run python scripts/run_faithfulness.py --config configs/base.yaml
uv run python scripts/run_stability.py --config configs/base.yaml
uv run python scripts/run_stats.py --config configs/base.yaml
uv run python scripts/run_robustness.py --config configs/base.yaml
uv run python scripts/make_tables.py --config configs/base.yaml
```

Useful options:

- `--force` runs a step again and replaces its old results.
- `--resume` continues after a crash, so KernelSHAP does not start from zero.
- `--detectors iforest` runs only the detectors you name.
- `--set key.path=value` changes one setting without editing the config.
- `--level 1` (only in `run_all.py`) is a shorter version: no insertion with R2, 15 noisy copies and no robustness step.
- `--compare-run ablation_A` (only in `run_robustness.py`) also plots the main run next to the ablation. Run the ablation first.

To compare two result folders, for example ours and one from Docker:

```
uv run python scripts/compare_results.py --reference results/main --candidate results/docker/main
```

## Docker

Docker runs the project in the same environment we used, so you don't need to install Python or any packages. You only need [Docker](https://docs.docker.com/get-started/get-docker/) and Git. No GPU is needed.

The commands below work in PowerShell, Linux and macOS terminals. Run them one by one.

**1. Download the project**

```
git clone https://github.com/kamalmustafayev07/feature-attributions-anomaly-detectors.git
cd feature-attributions-anomaly-detectors
```

**2. Download the data**

The data is not included in this repository. Download `dataset.csv` and `segments.csv` from <https://zenodo.org/records/15108715> and put both files in `data/raw/`.

**3. Build the image**

```
docker build -t opssat-xai .
```

The first build downloads all packages, so it takes a few minutes. The image needs about 4 GB of disk space.

**4. Run the tests**

```
docker run --rm opssat-xai uv run pytest -q
```

All tests should pass.

**5. Run the pipeline**

Start with the quick check. It runs every stage for Isolation Forest only and takes a few minutes:

```
docker run --rm -v "${PWD}/data/raw:/app/data/raw:ro" -v "${PWD}/results/docker:/app/results" -v "${PWD}/figures/docker:/app/figures" opssat-xai uv run python scripts/run_all.py --config configs/base.yaml --level 2 --detectors iforest --force
```

To run the full experiment (Isolation Forest and One-Class SVM), use the same command without `--detectors iforest`. It took about 3 hours on our laptop, mostly because KernelSHAP is slow:

```
docker run --rm -v "${PWD}/data/raw:/app/data/raw:ro" -v "${PWD}/results/docker:/app/results" -v "${PWD}/figures/docker:/app/figures" opssat-xai uv run python scripts/run_all.py --config configs/base.yaml --level 2 --force
```

For the other experiments, replace `configs/base.yaml` with `configs/ablation_A.yaml`, `configs/ablation_B.yaml` or `configs/extension.yaml` (kNN and autoencoder).

**6. Look at the results**

Results are saved in `results/docker/main/` and figures in `figures/docker/main/`. The easiest place to start is `results/docker/main/tables/`, which has the final tables in Markdown.

Good to know:

- The data folder is mounted read-only, so the container cannot change it.
- `--force` replaces the results of an earlier Docker run. It does not touch results outside `results/docker/`.
- On Linux, the output files belong to root. To delete them, use `sudo rm -rf results/docker figures/docker`.

## Where results land

The result files themselves are not in the repository, because they are large. `docs/results_summary.md` lists the main results of all four runs.

```
data/processed/splits.json                  row indices: train-nominal / validation nominals / validation anomalies / test
data/processed/<run>/scaler.joblib          StandardScaler fitted on the train nominals only (+ feature stats, correlations)
results/<run>/detection/                    summary.csv, <det>_val.json, <det>_test_metrics.json, ocsvm_grid.csv, models, scores_<det>.npz
results/<run>/<det>/attributions_clean.npz  SHAP / DEV / RND attributions and rankings of the explained test rows
results/<run>/<det>/faithfulness_{R1,R2}_{deletion,insertion}.csv, audc_per_anomaly.csv, faithfulness_meta.json
results/<run>/<det>/stability.csv, stability_summary.csv
results/<run>/stats/                        faithfulness_summary.csv, stability_summary.csv, final_faithfulness.csv, final_stability.csv, verdicts.json
results/<run>/robustness/                   correlation_groups.json, group_rankings.csv, disagreement*.csv, false_positives.csv, runtime/
results/<run>/tables/                       Markdown and LaTeX exports of the tables above
figures/<run>/                              faithfulness curves, stability box plots, example attributions, ablation comparison
```

`<run>` is `main`, `ablation_A`, `ablation_B` or `extension`, and `<det>` is the detector. `detection/<det>_test_metrics_fpr05.json` is the secondary operating point (validation 5%-FPR threshold).

## Reproducibility

All randomness derives from the single `seed` in `configs/base.yaml` through `numpy.random.SeedSequence`; every scikit-learn object receives an explicit `random_state`; the autoencoder uses `torch.manual_seed`, `torch.use_deterministic_algorithms(True)` and one thread during training; KernelSHAP seeds numpy with a per-row seed before each call.

Expected agreement across machines (encoded in `scripts/compare_results.py`):

| Output | Expected agreement |
|---|---|
| splits, scaler, Isolation Forest scores, TreeSHAP, DEV, RND, faithfulness curves and AUDC for `iforest` | bit-identical (tolerance 1e-6) |
| One-Class SVM scores | 1e-6 |
| KernelSHAP attributions (`ocsvm`, `knn`, `autoencoder`) and everything derived from them (`stats/`, `robustness/`, `tables/`) | ~1e-3 (different BLAS libraries) |
| autoencoder scores | ~1e-5 |
| timing and memory columns (`seconds`, `python_peak_bytes`, `peak_rss_bytes`) | not compared (machine-dependent) |

`run_all.py` writes `results/<run>/CHECKSUMS.txt` (SHA-256 of every result file except figures); check a copy with `uv run python scripts/checksum_results.py --dir results/main --verify`.

Each timed block records wall-clock seconds, the tracemalloc peak (numpy, not torch) and the process peak RSS; see `robustness/runtime/summary.csv`.

## Status

All four runs are finished. The main run and both ablations were run on two laptops with matching results (0 mismatches), and the Isolation Forest part was also checked in Docker. Details are in `docs/reproduction_log.md`.
