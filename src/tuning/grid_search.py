
from typing import Any, Callable, Mapping

from sklearn.model_selection import ParameterGrid

from src.evaluator import ScorerFn, evaluate_splits
from src.preprocessing import DatasetSplit


def grid_search_validation(
    scorer_factory: Callable[..., ScorerFn],
    param_grid: dict[str, list[Any]],
    splits: Mapping[int, DatasetSplit],
) -> dict[str, Any]:
    """
    Select hyperparameters by mean validation Average Precision
    across predefined dataset splits.

    The test partition is never accessed during tuning.
    """
    if not splits:
        raise ValueError("At least one dataset split is required.")

    candidates = list(ParameterGrid(param_grid))

    if not candidates:
        raise ValueError("Parameter grid must contain candidates.")

    best_params = None
    best_validation = None
    best_ap = float("-inf")
    history = []

    for params in candidates:
        scorer = scorer_factory(**params)

        validation = evaluate_splits(
            scorer,
            splits,
            partition="val",
        )

        mean_ap = validation["mean"]["ap"]

        history.append({
            "params": params,
            "mean": validation["mean"],
            "std": validation["std"],
        })

        if mean_ap > best_ap:
            best_ap = mean_ap
            best_params = params
            best_validation = validation

    return {
        "best_params": best_params,
        "best_validation": best_validation,
        "history": history,
    }
