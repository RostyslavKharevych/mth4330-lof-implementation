# Anomaly Detection Baselines

This directory contains three baseline anomaly detection models implemented using scikit-learn for comparison against our custom Local Outlier Factor (LOF) implementation.

All baselines use the same training-reference approach: fit on `X_train` and produce continuous anomaly scores for `X_eval`, where higher scores indicate greater abnormality.

## Implemented Models

### 1. k-Nearest Neighbors Distance (`knn_distance.py`)

Uses Euclidean distance to the k-th nearest training observation as an anomaly score

- **Class:** `KNNDistanceBaseline`
- **Scorer:** `make_knn_scorer(k=20)`
- **Hyperparameter:** `k` — number of nearest neighbors
- **Scoring:** Larger k-th neighbor distance indicates greater abnormality
- **Implementation:** `sklearn.neighbors.NearestNeighbors`

### 2. PCA Reconstruction Error (`pca_recon.py`)

Uses Principal Component Analysis to learn a lower-dimensional representation of the training data and measures squared reconstruction error for evaluation observations

- **Class:** `PCAReconstructionBaseline`
- **Scorer:** `make_pca_scorer(n_components=2)`
- **Hyperparameter:** `n_components` — number of retained principal components
- **Scoring:** Larger squared reconstruction error indicates greater abnormality
- **Implementation:** `sklearn.decomposition.PCA` with full SVD

### 3. Isolation Forest (`isolation_forest.py`)

Uses an ensemble of randomized isolation trees to identify observations that are easier to isolate from the training distribution

- **Class:** `IsolationForestBaseline`
- **Scorer:** `make_isolation_forest_scorer()`
- **Hyperparameters:** `n_estimators`, `max_samples`, and `random_state`
- **Scoring:** Negates scikit-learn's `score_samples()` output so higher values indicate greater abnormality
- **Implementation:** `sklearn.ensemble.IsolationForest`

## Evaluator Integration

All three baselines expose a scorer factory compatible with the shared `ScorerFn` interface in `src/evaluator.py`:

`scorer(X_train, X_eval) -> scores`

Each scorer:

1. Fits the model using training observations only
2. Scores validation or test observations without using their ground-truth labels
3. Returns a one-dimensional NumPy array containing one finite anomaly score per evaluation observation

The shared evaluation framework computes:

- **Average Precision (AP)** — primary ranking metric
- **ROC-AUC** — measures anomaly/normal ranking separation
- **Precision@n** — evaluates the highest-ranked observations, where n is the number of ground-truth anomalies

Unlike these training-reference baselines, the current custom LOF scorer operates transductively on the evaluation partition. This methodological distinction is documented for interpretation of the final benchmark.

## Testing

Each baseline has a dedicated test module under `tests/`:

| Baseline | Test File | Tests |
|---|---|---:|
| kNN Distance | `test_knn_baseline.py` | 12 |
| PCA Reconstruction Error | `test_pca_baseline.py` | 13 |
| Isolation Forest | `test_isolation_forest_baseline.py` | 17 |

Tests cover mathematical correctness or reference parity, input validation, reproducibility where applicable, anomaly-score behavior, and integration with the shared evaluator.

Run individual test modules from the repository root:

`python -m pytest tests/test_knn_baseline.py -v`

`python -m pytest tests/test_pca_baseline.py -v`

`python -m pytest tests/test_isolation_forest_baseline.py -v`

Run the full test suite:

`python -m pytest -q`

**Latest local verification:** 99 tests passed across the repository, including all three baselines

## Next Stage: Hyperparameter Tuning

All three baseline implementations are complete. The next stage is to evaluate hyperparameter configurations using validation Average Precision, then compare selected configurations on held-out test partitions across five random seeds.

Datasets:

- ODDS Thyroid
- ADBench Cardio
- Credit Card Fraud — 20,000 sampled observations

The baseline implementations remain separate from the tuning framework to preserve modularity and allow consistent evaluation.
