
import numpy as np
from scipy.spatial.distance import cdist


def validate_input(X: np.ndarray) -> np.ndarray:
    """
    Validate a feature matrix for pairwise Euclidean distance calculation.

    Returns:
        A two-dimensional NumPy array with dtype float64.
    """
    try:
        X = np.asarray(X, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError("Input must contain numerical values.") from exc

    if X.ndim != 2:
        raise ValueError("Input must be a 2D array.")

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Input must contain observations and features.")

    if not np.all(np.isfinite(X)):
        raise ValueError("Input contains NaN or infinite values.")

    return X


def pairwise_euclidean_distances(X: np.ndarray) -> np.ndarray:
    """
    Compute pairwise Euclidean distances between observations.

    Args:
        X: Feature matrix of shape (n_samples, n_features).

    Returns:
        Symmetric distance matrix of shape (n_samples, n_samples).
    """
    X = validate_input(X)
    distances = cdist(X, X, metric="euclidean")
    np.fill_diagonal(distances, 0.0)
    return distances


def pairwise_euclidean_distances_between(
    X_query: np.ndarray,
    X_reference: np.ndarray,
) -> np.ndarray:
    """
    Compute pairwise Euclidean distances between query rows and reference rows.

    Args:
        X_query: Query feature matrix of shape (n_query, n_features).
        X_reference: Reference feature matrix of shape (n_ref, n_features).

    Returns:
        Distance matrix of shape (n_query, n_ref).
    """
    X_q = validate_input(X_query)
    X_r = validate_input(X_reference)
    if X_q.shape[1] != X_r.shape[1]:
        raise ValueError(
            f"Feature count mismatch between X_query ({X_q.shape[1]}) and X_reference ({X_r.shape[1]})."
        )
    return cdist(X_q, X_r, metric="euclidean")
