
import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from baselines.isolation_forest import make_isolation_forest_scorer
from baselines.knn_distance import make_knn_scorer
from baselines.pca_recon import make_pca_scorer

from src.data_loader import load_dataset
from src.evaluator import evaluate_split_with_scores, make_lof_scorer
from src.preprocessing import (
    DEFAULT_SEEDS,
    DatasetSplit,
    generate_preprocessed_splits,
)
from src.tuning.grid_search import grid_search_validation

DATASET_ORDER: tuple[str, ...] = ("thyroid", "cardio", "creditcard")
MODEL_ORDER: tuple[str, ...] = ("lof", "knn", "pca", "isolation_forest")

SCORER_FACTORIES = {
    "lof": make_lof_scorer,
    "knn": make_knn_scorer,
    "pca": make_pca_scorer,
    "isolation_forest": make_isolation_forest_scorer,
}

PCA_GRIDS = {
    "thyroid": [1, 2, 3, 4, 5],
    "cardio": [1, 2, 4, 6, 8, 12, 15],
    "creditcard": [1, 2, 5, 10, 15, 20, 25],
}


def build_parameter_grid(
    model_name: str,
    dataset_name: str,
    n_features: int,
) -> dict[str, list[Any]]:
    """Return the predefined search grid for a model and dataset."""

    if model_name == "lof":
        return {"min_pts": [10, 20, 30, 40, 50, 75, 100, 150]}

    if model_name == "knn":
        return {"k": [10, 20, 30, 40, 50, 75, 100, 150]}

    if model_name == "pca":
        candidates = [
            n for n in PCA_GRIDS[dataset_name]
            if n < n_features
        ]
        if not candidates:
            raise ValueError("No valid PCA components for this dataset.")
        return {"n_components": candidates}

    if model_name == "isolation_forest":
        return {
            "n_estimators": [100, 200],
            "max_samples": [128, 256, 512],
        }

    raise ValueError(f"Unknown model: {model_name}")


def _load_dataset_and_splits(
    dataset_name: str,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    data_dir: Optional[Path | str] = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, DatasetSplit]]:
    """
    Load dataset and build standardized 60/20/20 splits.

    For Credit Card, splits the full 284,807-row dataset first so validation and
    test partitions retain the natural ~0.17% fraud rate, then subsamples only
    X_train to 12,000 rows per seed before fitting StandardScaler strictly on X_train.
    """
    X, y = load_dataset(dataset_name, data_dir=data_dir)
    max_train_samples = 12_000 if dataset_name == "creditcard" else None
    splits = generate_preprocessed_splits(
        X,
        y,
        seeds=seeds,
        scale=True,
        max_train_samples=max_train_samples,
    )
    return X, y, splits


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON payload with parent directory creation and NaN rejection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)


def run_validation_experiments(
    dataset_name: str,
    model_name: str,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    data_dir: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Tune one model on validation data for each random seed."""

    if model_name not in SCORER_FACTORIES:
        raise ValueError(f"Unknown model: {model_name}")

    X, _, splits = _load_dataset_and_splits(
        dataset_name,
        seeds=seeds,
        data_dir=data_dir,
    )

    param_grid = build_parameter_grid(
        model_name,
        dataset_name,
        n_features=X.shape[1],
    )

    scorer_factory = SCORER_FACTORIES[model_name]
    results_by_seed = {}

    for seed, split in splits.items():
        # Tune using only this seed's validation partition.
        result = grid_search_validation(
            scorer_factory=scorer_factory,
            param_grid=param_grid,
            splits={seed: split},
        )

        results_by_seed[str(seed)] = {
            "best_params": result["best_params"],
            "best_validation": result["best_validation"]["per_seed"][seed],
            "history": result["history"],
        }

    return {
        "dataset": dataset_name,
        "model": model_name,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "seeds": list(splits.keys()),
        "parameter_grid": param_grid,
        "selection_metric": "ap",
        "results_by_seed": results_by_seed,
    }


def _aggregate_test_summary(
    results_by_seed: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    """Compute mean and std across seeds for test metrics and wall-clock runtime."""
    metric_keys = ("ap", "roc_auc", "precision_at_1pct", "precision_at_n")
    summary_values: dict[str, list[float]] = {
        **{k: [] for k in metric_keys},
        "runtime_sec": [],
    }
    for seed_entry in results_by_seed.values():
        for k in metric_keys:
            summary_values[k].append(float(seed_entry["test_metrics"][k]))
        summary_values["runtime_sec"].append(float(seed_entry["runtime_sec"]))

    return {
        "mean": {k: float(np.mean(vals)) for k, vals in summary_values.items()},
        "std": {k: float(np.std(vals)) for k, vals in summary_values.items()},
    }


def run_test_experiments(
    dataset_name: str,
    model_name: str,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    data_dir: Optional[Path | str] = None,
    validation_report: Optional[Mapping[str, Any]] = None,
    raw_scores_dir: Path = Path("results/raw_scores"),
) -> dict[str, Any]:
    """
    Evaluate validation-selected hyperparameters once on held-out X_test per seed.

    Saves raw per-seed y_test labels and continuous anomaly scores as compressed
    `.npz` archives under `raw_scores_dir` and returns aggregated mean +/- std metrics.
    """
    if model_name not in SCORER_FACTORIES:
        raise ValueError(f"Unknown model: {model_name}")

    X, _, splits = _load_dataset_and_splits(
        dataset_name,
        seeds=seeds,
        data_dir=data_dir,
    )

    if validation_report is None:
        validation_report = run_validation_experiments(
            dataset_name,
            model_name,
            seeds=seeds,
            data_dir=data_dir,
        )
    else:
        if (
            validation_report.get("dataset") != dataset_name
            or validation_report.get("model") != model_name
        ):
            raise ValueError(
                f"Validation report mismatch: expected ({dataset_name}, {model_name}), "
                f"got ({validation_report.get('dataset')}, {validation_report.get('model')})."
            )

    scorer_factory = SCORER_FACTORIES[model_name]
    raw_scores_dir = Path(raw_scores_dir)
    raw_scores_dir.mkdir(parents=True, exist_ok=True)

    results_by_seed: dict[str, dict[str, Any]] = {}
    val_by_seed = validation_report["results_by_seed"]

    for seed, split in splits.items():
        seed_key = str(seed)
        if seed_key not in val_by_seed:
            raise KeyError(f"Seed {seed} missing from validation_report['results_by_seed'].")

        best_params = dict(val_by_seed[seed_key]["best_params"])
        val_metrics = dict(val_by_seed[seed_key]["best_validation"])

        scorer = scorer_factory(**best_params)
        scores, test_metrics, runtime_sec = evaluate_split_with_scores(
            scorer,
            split,
            partition="test",
        )

        raw_path = raw_scores_dir / f"{dataset_name}_{model_name}_seed{seed}.npz"
        np.savez_compressed(
            raw_path,
            y_test=split.y_test,
            scores=scores,
            seed=np.int64(seed),
        )

        results_by_seed[seed_key] = {
            "best_params": best_params,
            "n_test": int(len(split.y_test)),
            "n_test_anomalies": int(np.sum(split.y_test == 1)),
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "runtime_sec": runtime_sec,
            "raw_scores_path": str(raw_path),
        }

    first_seed_entry = next(iter(results_by_seed.values()))
    return {
        "dataset": dataset_name,
        "model": model_name,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_test": int(first_seed_entry["n_test"]),
        "n_test_anomalies": int(first_seed_entry["n_test_anomalies"]),
        "seeds": list(splits.keys()),
        "selection_metric": "ap",
        "results_by_seed": results_by_seed,
        "summary": _aggregate_test_summary(results_by_seed),
    }


def write_summary_tables(
    reports: Sequence[Mapping[str, Any]],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write aggregated mean +/- std test metrics to CSV and Markdown tables."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "summary_table.csv"
    md_path = output_dir / "summary_table.md"

    fieldnames = [
        "dataset",
        "model",
        "n_samples",
        "n_features",
        "n_test",
        "n_test_anomalies",
        "ap_mean",
        "ap_std",
        "roc_auc_mean",
        "roc_auc_std",
        "precision_at_1pct_mean",
        "precision_at_1pct_std",
        "precision_at_n_mean",
        "precision_at_n_std",
        "runtime_sec_mean",
        "runtime_sec_std",
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for report in reports:
            mean = report["summary"]["mean"]
            std = report["summary"]["std"]
            writer.writerow({
                "dataset": report["dataset"],
                "model": report["model"],
                "n_samples": report["n_samples"],
                "n_features": report["n_features"],
                "n_test": report["n_test"],
                "n_test_anomalies": report["n_test_anomalies"],
                "ap_mean": f"{mean['ap']:.6f}",
                "ap_std": f"{std['ap']:.6f}",
                "roc_auc_mean": f"{mean['roc_auc']:.6f}",
                "roc_auc_std": f"{std['roc_auc']:.6f}",
                "precision_at_1pct_mean": f"{mean['precision_at_1pct']:.6f}",
                "precision_at_1pct_std": f"{std['precision_at_1pct']:.6f}",
                "precision_at_n_mean": f"{mean['precision_at_n']:.6f}",
                "precision_at_n_std": f"{std['precision_at_n']:.6f}",
                "runtime_sec_mean": f"{mean['runtime_sec']:.6f}",
                "runtime_sec_std": f"{std['runtime_sec']:.6f}",
            })

    md_lines = [
        "# Held-Out Test Benchmark Summary (5 Seeds, Mean ± Std)",
        "",
        "| Dataset | Model | n | d | n_test | n_test_anomalies | AP | ROC-AUC | Precision@1% | Precision@n | Test Runtime (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        mean = report["summary"]["mean"]
        std = report["summary"]["std"]
        md_lines.append(
            f"| {report['dataset']} | {report['model']} | {report['n_samples']} | {report['n_features']} "
            f"| {report['n_test']} | {report['n_test_anomalies']} "
            f"| {mean['ap']:.4f} ± {std['ap']:.4f} "
            f"| {mean['roc_auc']:.4f} ± {std['roc_auc']:.4f} "
            f"| {mean['precision_at_1pct']:.4f} ± {std['precision_at_1pct']:.4f} "
            f"| {mean['precision_at_n']:.4f} ± {std['precision_at_n']:.4f} "
            f"| {mean['runtime_sec']:.4f} ± {std['runtime_sec']:.4f} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return csv_path, md_path


def _load_matching_validation_report(
    val_path: Path,
    dataset_name: str,
    model_name: str,
    seeds: Sequence[int],
) -> Optional[dict[str, Any]]:
    """Return cached validation JSON if dataset, model, and seeds match."""
    if not val_path.is_file():
        return None
    with val_path.open("r", encoding="utf-8") as f:
        report = json.load(f)
    if (
        report.get("dataset") != dataset_name
        or report.get("model") != model_name
        or list(report.get("seeds", [])) != list(seeds)
    ):
        return None
    return report


def run_all_benchmarks(
    *,
    datasets: Sequence[str] = DATASET_ORDER,
    models: Sequence[str] = MODEL_ORDER,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    data_dir: Optional[Path | str] = None,
    validation_dir: Path = Path("results/validation"),
    test_dir: Path = Path("results/test"),
    raw_scores_dir: Path = Path("results/raw_scores"),
    reuse_validation: bool = True,
) -> list[dict[str, Any]]:
    """Run validation tuning (or reuse cached) and single X_test evaluation across all pairs."""
    validation_dir = Path(validation_dir)
    test_dir = Path(test_dir)
    raw_scores_dir = Path(raw_scores_dir)

    test_reports: list[dict[str, Any]] = []
    for dataset_name in datasets:
        for model_name in models:
            val_path = validation_dir / f"{dataset_name}_{model_name}.json"
            val_report = (
                _load_matching_validation_report(val_path, dataset_name, model_name, seeds)
                if reuse_validation
                else None
            )
            if val_report is None:
                val_report = run_validation_experiments(
                    dataset_name,
                    model_name,
                    seeds=seeds,
                    data_dir=data_dir,
                )
                _write_json(val_path, val_report)

            test_report = run_test_experiments(
                dataset_name,
                model_name,
                seeds=seeds,
                data_dir=data_dir,
                validation_report=val_report,
                raw_scores_dir=raw_scores_dir,
            )
            _write_json(test_dir / f"{dataset_name}_{model_name}.json", test_report)
            test_reports.append(test_report)

    write_summary_tables(test_reports, test_dir)
    return test_reports


def main():
    parser = argparse.ArgumentParser(
        description="Run validation tuning and/or held-out X_test anomaly detection benchmarks."
    )
    parser.add_argument(
        "--mode",
        choices=["validation", "test", "all"],
        default="validation",
        help="Run validation tuning only, single held-out X_test evaluation, or full benchmark suite.",
    )
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_ORDER),
        default=None,
    )
    parser.add_argument(
        "--model",
        choices=sorted(SCORER_FACTORIES),
        default=None,
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
    )
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--validation-dir", type=Path, default=Path("results/validation"))
    parser.add_argument("--test-dir", type=Path, default=Path("results/test"))
    parser.add_argument("--raw-scores-dir", type=Path, default=Path("results/raw_scores"))
    parser.add_argument(
        "--fresh-validation",
        action="store_true",
        help="Re-run validation grid search instead of reusing matching results/validation/*.json.",
    )

    args = parser.parse_args()
    seeds = tuple(args.seeds)

    if args.mode == "all":
        datasets = (args.dataset,) if args.dataset else DATASET_ORDER
        models = (args.model,) if args.model else MODEL_ORDER
        reports = run_all_benchmarks(
            datasets=datasets,
            models=models,
            seeds=seeds,
            data_dir=args.data_dir,
            validation_dir=args.validation_dir,
            test_dir=args.test_dir,
            raw_scores_dir=args.raw_scores_dir,
            reuse_validation=not args.fresh_validation,
        )
        print(f"Saved held-out test reports and summary tables to {args.test_dir}")
        for report in reports:
            mean = report["summary"]["mean"]
            std = report["summary"]["std"]
            print(
                f"{report['dataset']:10s} | {report['model']:16s} | "
                f"AP={mean['ap']:.4f}±{std['ap']:.4f} | "
                f"AUC={mean['roc_auc']:.4f}±{std['roc_auc']:.4f} | "
                f"P@1%={mean['precision_at_1pct']:.4f}±{std['precision_at_1pct']:.4f} | "
                f"P@n={mean['precision_at_n']:.4f}±{std['precision_at_n']:.4f}"
            )
        return

    if not args.dataset or not args.model:
        parser.error("--dataset and --model are required unless --mode all is used.")

    if args.mode == "validation":
        report = run_validation_experiments(
            args.dataset,
            args.model,
            seeds=seeds,
            data_dir=args.data_dir,
        )
        output = args.output or (args.validation_dir / f"{args.dataset}_{args.model}.json")
        _write_json(output, report)
        print(f"Saved validation results to {output}")
        for seed, result in report["results_by_seed"].items():
            print(
                f"Seed {seed}: "
                f"best={result['best_params']}, "
                f"AP={result['best_validation']['ap']:.4f}"
            )
        return

    val_path = args.validation_dir / f"{args.dataset}_{args.model}.json"
    val_report = (
        _load_matching_validation_report(val_path, args.dataset, args.model, seeds)
        if not args.fresh_validation
        else None
    )
    report = run_test_experiments(
        args.dataset,
        args.model,
        seeds=seeds,
        data_dir=args.data_dir,
        validation_report=val_report,
        raw_scores_dir=args.raw_scores_dir,
    )
    output = args.output or (args.test_dir / f"{args.dataset}_{args.model}.json")
    _write_json(output, report)
    mean = report["summary"]["mean"]
    std = report["summary"]["std"]
    print(f"Saved held-out test results to {output}")
    print(
        f"Test summary ({args.dataset} / {args.model}): "
        f"AP={mean['ap']:.4f}±{std['ap']:.4f}, "
        f"AUC={mean['roc_auc']:.4f}±{std['roc_auc']:.4f}, "
        f"P@1%={mean['precision_at_1pct']:.4f}±{std['precision_at_1pct']:.4f}, "
        f"P@n={mean['precision_at_n']:.4f}±{std['precision_at_n']:.4f}"
    )


if __name__ == "__main__":
    main()
