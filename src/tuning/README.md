# Hyperparameter Tuning & Benchmark Runner

This package performs validation-only hyperparameter selection and single held-out `X_test` evaluation across all five stratified seeds (`42, 123, 456, 789, 1011`).

## Protocol Guarantees
- **Validation-Only Tuning:** Hyperparameter grids (`lof`: 8 `min_pts` values; `knn`: 8 `k` values; `pca`: 7 `n_components` values on Cardio/Credit Card, 5 max possible on `d=6` Thyroid; `isolation_forest`: 6 `(n_estimators, max_samples)` combinations) are selected strictly by Average Precision (AP) computed against `y_val` on `X_val`.
- **Single Held-Out Test Touch:** `X_test` and `y_test` are never accessed during preprocessing, scaler fitting, model fitting, or hyperparameter selection, and are evaluated **once** per seed after validation tuning finishes.
- **Credit Card Split-Before-Subsample:** All 284,807 Credit Card rows are stratified-split 60/20/20 first so `X_val` and `X_test` retain the natural `~0.1727%` fraud rate; only `X_train` is subsampled per seed to 12,000 rows (keeping all ~295 training frauds).
- **Pre-Specified Alert Budget:** Alongside `AP`, `ROC-AUC`, and `Precision@n`, reports record `n_test`, `n_test_anomalies`, and tie-averaged `Precision@1%` (`B = max(1, round(0.01 * n_test))`), chosen strictly prior to inspecting `y_test`.

## Commands

Run validation-only tuning for a single dataset and model:

```bash
python -m src.tuning.run_experiments --mode validation --dataset thyroid --model lof
```

Run single held-out `X_test` evaluation (reusing matching validation results if present, or pass `--fresh-validation`):

```bash
python -m src.tuning.run_experiments --mode test --dataset thyroid --model lof
```

Run the full benchmark across all 3 datasets (`thyroid`, `cardio`, `creditcard`) and all 4 detectors (`lof`, `knn`, `pca`, `isolation_forest`), saving `results/test/summary_table.{csv,md}` and `results/raw_scores/*.npz`:

```bash
python -m src.tuning.run_experiments --mode all
```

Export 300 DPI `.png` and vector `.pdf` figures to `results/figures/` for the PDF presentation deck and LaTeX report:

```bash
python -m src.evaluation.visualize
```
