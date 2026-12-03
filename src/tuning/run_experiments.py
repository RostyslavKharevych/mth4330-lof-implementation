
import argparse
import json
from pathlib import Path
from typing import Any

from baselines.knn_distance import make_knn_scorer
from baselines.pca_recon import make_pca_scorer
from baselines.isolation_forest import make_isolation_forest_scorer

from src.data_loader import load_dataset
from src.evaluator import make_lof_scorer
from src.preprocessing import (
    DEFAULT_SEEDS,
    generate_preprocessed_splits,
)
from src.tuning.grid_search import grid_search_validation


SCORER_FACTORIES = {
    "lof": make_lof_scorer,
    "knn": make_knn_scorer,
    "pca": make_pca_scorer,
    "isolation_forest": make_isolation_forest_scorer,
}

PCA_GRIDS = {
    "thyroid": [1, 2, 3, 4, 5],
    "cardio": [1, 2, 5, 10, 15, 20],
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


def run_validation_experiments(
    dataset_name: str,
    model_name: str,
    *,
    seeds=DEFAULT_SEEDS,
    data_dir=None,
) -> dict[str, Any]:
    """Tune one model on validation data for each random seed."""

    if model_name not in SCORER_FACTORIES:
        raise ValueError(f"Unknown model: {model_name}")

    # Keep credit-card sampling fixed across all split seeds.
    loader_kwargs = {}
    if dataset_name == "creditcard":
        loader_kwargs = {
            "n_samples": 20_000,
            "random_state": 42,
        }

    X, y = load_dataset(
        dataset_name,
        data_dir=data_dir,
        **loader_kwargs,
    )

    splits = generate_preprocessed_splits(
        X, y, seeds=seeds, scale=True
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


def main():
    parser = argparse.ArgumentParser(
        description="Run validation-only anomaly detector tuning."
    )
    parser.add_argument(
        "--dataset",
        choices=["thyroid", "cardio", "creditcard"],
        required=True,
    )
    parser.add_argument(
        "--model",
        choices=sorted(SCORER_FACTORIES),
        required=True,
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
    )
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()

    report = run_validation_experiments(
        args.dataset,
        args.model,
        seeds=tuple(args.seeds),
        data_dir=args.data_dir,
    )

    output = args.output or (
        Path("results/validation")
        / f"{args.dataset}_{args.model}.json"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)

    print(f"Saved validation results to {output}")
    for seed, result in report["results_by_seed"].items():
        print(
            f"Seed {seed}: "
            f"best={result['best_params']}, "
            f"AP={result['best_validation']['ap']:.4f}"
        )


if __name__ == "__main__":
    main()
