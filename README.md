# Local Outlier Factor (LOF) Implementation

Custom Python/NumPy implementation of the Local Outlier Factor (LOF) algorithm from scratch for MTH 4330, benchmarked against three classical anomaly detectors across stratified multi-seed splits.

## Project Scope
* **Core Algorithm:** Local Outlier Factor (LOF) built from scratch in Python/NumPy (`src/model/`), verified to `<= 1e-10` numerical parity against `scikit-learn` on tie-free data.
* **Baselines:** k-Nearest Neighbors (k-NN) distance, PCA reconstruction error, and Isolation Forest (`baselines/`).
* **Evaluation Protocol:** 5 deterministic stratified 60/20/20 splits (`seeds = 42, 123, 456, 789, 1011`) with leak-free `StandardScaler` fit strictly on `X_train`, validation-only hyperparameter selection by Average Precision (AP), and a single held-out `X_test` evaluation measuring AP, ROC-AUC, tie-averaged Precision@n, and runtime.
* **Presentation & Report Outputs:** High-resolution 300 DPI `.png` and vector `.pdf` figures (`results/figures/`) alongside aggregated mean ± std summary tables (`results/test/`).

---

## Benchmark Datasets

Download the three datasets and place them under `data/raw/` (raw data files are gitignored):

| Dataset | Source | Save Path | Samples (`n`) | Features (`d`) | Anomalies |
|---|---|---|---:|---:|---:|
| **ODDS Thyroid** | [ODDS Repository](https://shebuti.com/outlier-detection-datasets-odds/) | `data/raw/thyroid.mat` | 3,772 | 6 | 93 (2.47%) |
| **ADBench Cardio** | [ADBench `6_cardio.npz`](https://github.com/Minqi824/ADBench/blob/main/adbench/datasets/Classical/6_cardio.npz) | `data/raw/6_cardio.npz` | 1,831 | 21 | 176 (9.61%) |
| **Credit Card Fraud** | [Kaggle Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | `data/raw/creditcard.csv` | 20,000* | 29 | 492 (2.46%) |

*\*The loader deterministically subsamples `n = 20,000` transactions (`random_state=42`), retaining all 492 fraud cases and dropping `Time` (`V1`–`V28` + `Amount`).*

Ground-truth labels are used strictly for validation selection and test evaluation, never for training unsupervised detectors.

---

## End-to-End Pipeline

1. **Environment Setup**

   ```bash
   git clone https://github.com/RostyslavKharevych/mth4330-lof-implementation.git
   cd mth4330-lof-implementation
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Dataset Placement**

   Place `thyroid.mat`, `6_cardio.npz`, and `creditcard.csv` into `data/raw/` as listed in the table above.

3. **Run the Test Suite**

   ```bash
   pytest -v
   ```

4. **Run Validation Tuning & Held-Out `X_test` Benchmark**

   ```bash
   python -m src.tuning.run_experiments --mode all
   ```

   This selects hyperparameters on `X_val` (reusing matching `results/validation/*.json` unless `--fresh-validation` is passed), evaluates each seed's winning configuration once on `X_test`, and writes:
   * Per-model test reports: `results/test/<dataset>_<model>.json`
   * Aggregated tables: `results/test/summary_table.csv` and `results/test/summary_table.md`
   * Raw per-seed scores (gitignored): `results/raw_scores/<dataset>_<model>_seed<seed>.npz`

5. **Generate Presentation & Report Figures**

   ```bash
   python -m src.evaluation.visualize
   ```

   Exports 300 DPI `.png` and vector `.pdf` figures into `results/figures/` (`pr_roc_curves_<dataset>`, `pr_roc_overview`, `minpts_sensitivity`, `sklearn_parity_and_runtime`, and `benchmark_summary_bars`).

---

## Repository Structure

* `src/data_pipeline/` & `src/data_loader.py`, `src/preprocessing.py`: Dataset loaders and leak-free 5-seed 60/20/20 stratified splitters.
* `src/model/`: From-scratch LOF pipeline (`distances.py`, `neighborhoods.py`, `reachability.py`, `lrd.py`, `lof.py`, `_utils.py`).
* `src/evaluation/` & `src/metrics.py`, `src/evaluator.py`: Evaluation metrics (AP, ROC-AUC, tie-averaged Precision@n), `ScorerFn` harness, and `visualize.py` figure generator.
* `src/tuning/`: Validation grid search (`grid_search.py`) and end-to-end benchmark runner (`run_experiments.py`).
* `baselines/`: Scikit-learn baseline wrappers (`knn_distance.py`, `pca_recon.py`, `isolation_forest.py`) implementing `ScorerFn`.
* `tests/`: Unit, parity, integration, and visualization smoke tests (`109` tests).
* `results/test/` & `results/validation/`: Saved benchmark tables and per-seed JSON reports.
* `results/figures/`: Exported `.png` (300 DPI) and vector `.pdf` figures for the PDF presentation deck and LaTeX report.
