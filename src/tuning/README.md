# Hyperparameter Tuning & Benchmark Runner

This package performs validation-only hyperparameter selection and single held-out `X_test` evaluation across all five stratified seeds (`42, 123, 456, 789, 1011`).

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
