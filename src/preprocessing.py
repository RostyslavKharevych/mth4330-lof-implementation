from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 456, 789, 1011)


@dataclass(frozen=True)
class DatasetSplit:
    """Container holding train/validation/test feature matrices, labels, seed, and fitted scaler."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    seed: int
    scaler: Optional[StandardScaler] = None


def stratified_train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int = 42,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
) -> DatasetSplit:
    """
    Create a deterministic stratified 60/20/20 train/validation/test split.

    Args:
        X: Feature matrix of shape (N, d).
        y: Binary label array of shape (N,).
        random_state: Seed controlling both stratified split stages.
        train_ratio: Fraction allocated to the training set.
        val_ratio: Fraction allocated to the validation set.
        test_ratio: Fraction allocated to the test set.

    Returns:
        DatasetSplit with unscaled float64 features and int64 labels.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64).ravel()

    if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"Mismatched or invalid input shapes: X={X_arr.shape}, y={y_arr.shape}."
        )
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-9):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}."
        )

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_arr,
        y_arr,
        train_size=train_ratio,
        stratify=y_arr,
        random_state=random_state,
    )

    val_fraction_of_temp = val_ratio / (val_ratio + test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        train_size=val_fraction_of_temp,
        stratify=y_temp,
        random_state=random_state,
    )

    return DatasetSplit(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        seed=random_state,
        scaler=None,
    )


def subsample_training_split(
    split: DatasetSplit,
    max_train_samples: int,
    random_state: Optional[int] = None,
) -> DatasetSplit:
    """
    Subsample only the training partition after splitting while leaving val and test untouched.

    Retains all training anomalies (y_train == 1) and deterministically samples
    normal training rows (y_train == 0) so total training rows equal max_train_samples.
    """
    if (
        isinstance(max_train_samples, (bool, np.bool_))
        or not isinstance(max_train_samples, (int, np.integer))
        or max_train_samples < 1
    ):
        raise ValueError(f"max_train_samples must be a positive integer, got {max_train_samples!r}.")

    n_train = len(split.y_train)
    if n_train <= max_train_samples:
        return split

    fraud_indices = np.flatnonzero(split.y_train == 1)
    normal_indices = np.flatnonzero(split.y_train == 0)
    n_fraud = len(fraud_indices)
    if max_train_samples < n_fraud:
        raise ValueError(
            f"max_train_samples ({max_train_samples}) cannot be smaller than training anomalies ({n_fraud})."
        )

    n_normal_keep = max_train_samples - n_fraud
    if n_normal_keep > len(normal_indices):
        raise ValueError(
            f"Requested {n_normal_keep} normal training samples, but only {len(normal_indices)} available."
        )

    rng = np.random.default_rng(split.seed if random_state is None else random_state)
    sampled_normal = rng.choice(normal_indices, size=n_normal_keep, replace=False)
    combined = np.concatenate([fraud_indices, sampled_normal])
    shuffled = combined[rng.permutation(len(combined))]

    return DatasetSplit(
        X_train=split.X_train[shuffled],
        X_val=split.X_val,
        X_test=split.X_test,
        y_train=split.y_train[shuffled],
        y_val=split.y_val,
        y_test=split.y_test,
        seed=split.seed,
        scaler=None,
    )


def standardize_split(split: DatasetSplit) -> DatasetSplit:
    """
    Standardize train, validation, and test features without data leakage.

    Fits StandardScaler strictly on split.X_train and transforms all three
    partitions using only training mean and standard deviation. Zero-variance
    columns in X_train keep scale_ = 1.0 so no division by zero occurs.
    """
    scaler = StandardScaler()
    scaler.fit(split.X_train)

    # Explicitly guard zero-variance columns (StandardScaler also sets 0 -> 1.0)
    if scaler.scale_ is not None:
        scaler.scale_ = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)

    X_train_scaled = np.asarray(scaler.transform(split.X_train), dtype=np.float64)
    X_val_scaled = np.asarray(scaler.transform(split.X_val), dtype=np.float64)
    X_test_scaled = np.asarray(scaler.transform(split.X_test), dtype=np.float64)

    return DatasetSplit(
        X_train=X_train_scaled,
        X_val=X_val_scaled,
        X_test=X_test_scaled,
        y_train=split.y_train,
        y_val=split.y_val,
        y_test=split.y_test,
        seed=split.seed,
        scaler=scaler,
    )


def generate_preprocessed_splits(
    X: np.ndarray,
    y: np.ndarray,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    scale: bool = True,
    max_train_samples: Optional[int] = None,
) -> dict[int, DatasetSplit]:
    """
    Generate deterministic 60/20/20 stratified splits across multiple random seeds.

    Args:
        X: Feature matrix of shape (N, d).
        y: Binary label vector of shape (N,).
        seeds: Sequence of distinct integer seeds (defaults to DEFAULT_SEEDS).
        scale: When True, apply leak-free training-only standardization to each split.
        max_train_samples: Optional cap applied strictly to X_train/y_train after
            stratified splitting (keeping all training anomalies and untouched val/test).

    Returns:
        Dictionary mapping each seed to its DatasetSplit.
    """
    if len(seeds) == 0:
        raise ValueError("seeds must contain at least one random seed.")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must be distinct, got {list(seeds)}.")

    splits: dict[int, DatasetSplit] = {}
    for seed in seeds:
        split = stratified_train_val_test_split(X, y, random_state=seed)
        if max_train_samples is not None:
            split = subsample_training_split(
                split, max_train_samples=max_train_samples, random_state=seed
            )
        splits[seed] = standardize_split(split) if scale else split
    return splits
