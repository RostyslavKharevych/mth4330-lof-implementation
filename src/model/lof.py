import numpy as np

from ._utils import NeighborhoodInput, is_rectangular_neighborhoods, pad_neighborhoods
from .distances import (
    pairwise_euclidean_distances,
    pairwise_euclidean_distances_between,
    validate_input,
)
from .lrd import calculate_lrd_vectorized
from .neighborhoods import calculate_minpts_neighborhoods
from .reachability import calculate_reachability_distances


def calculate_lof_iterative(
    neighborhood_indices: NeighborhoodInput,
    lrd_array: np.ndarray
) -> np.ndarray:
    """
    Calculate Local Outlier Factor (LOF) for each point using explicit loops.

    Args:
        neighborhood_indices: An (N, k) array or length-N sequence of 1D neighbor index arrays.
        lrd_array (np.ndarray): A 1D array of length N containing the Local Reachability Density.

    Returns:
        np.ndarray: A 1D array of length N containing the LOF scores.
    """
    n_points = len(neighborhood_indices)
    if n_points == 0:
        return np.empty(0, dtype=float)

    lof_scores = np.zeros(n_points, dtype=float)

    # 1. For each point p...
    for p in range(n_points):
        neighbors = neighborhood_indices[p]
        k_p = len(neighbors)
        if k_p == 0:
            raise ValueError("Every point must have at least one neighbor.")

        lrd_p = lrd_array[p]
        sum_ratios = 0.0

        # ...iterate through its neighbors (o in N_MinPts[p])
        for o in neighbors:
            lrd_o = lrd_array[o]

            # 2. Calculate the ratio of the neighbor's LRD to the point's own LRD
            # 3. Sum all these ratios
            sum_ratios += lrd_o / lrd_p

        # 4. Divide the sum by the number of neighbors
        lof_scores[p] = sum_ratios / k_p

    # 5. Return array of LOF scores
    return lof_scores


def calculate_lof_vectorized(
    neighborhood_indices: NeighborhoodInput,
    lrd_array: np.ndarray
) -> np.ndarray:
    """
    Calculate Local Outlier Factor (LOF) using efficient vectorized NumPy operations.

    Args:
        neighborhood_indices: An (N, k) array or length-N sequence of 1D neighbor index arrays.
        lrd_array (np.ndarray): A 1D array of length N containing the Local Reachability Density.

    Returns:
        np.ndarray: A 1D array of length N containing the LOF scores.
    """
    if is_rectangular_neighborhoods(neighborhood_indices):
        n_points, k = neighborhood_indices.shape
        if n_points == 0:
            return np.empty(0, dtype=float)
        if k == 0:
            raise ValueError("Every point must have at least one neighbor.")

        lrd_neighbors = lrd_array[neighborhood_indices]
        return np.mean(lrd_neighbors / lrd_array[:, np.newaxis], axis=1)

    padded_indices, mask, counts = pad_neighborhoods(neighborhood_indices)
    if len(counts) == 0:
        return np.empty(0, dtype=float)

    lrd_neighbors = np.where(mask, lrd_array[padded_indices], 0.0)
    sum_lrd_neighbors = np.sum(lrd_neighbors, axis=1)
    return sum_lrd_neighbors / (counts * lrd_array)


class InductiveLOF:
    """
    Inductive (novelty=True) Local Outlier Factor detector.

    Fits training k-distances, neighborhoods, and LRDs strictly on X_train,
    then scores unseen X_eval samples against the stored training distribution
    using chunked pairwise distances to bound peak evaluation memory.
    """

    def __init__(
        self,
        min_pts: int = 20,
        epsilon: float = 1e-10,
        max_chunk_bytes: int = 128 * 1024 * 1024,
    ) -> None:
        if isinstance(min_pts, (bool, np.bool_)) or not isinstance(min_pts, (int, np.integer)):
            raise ValueError(f"min_pts must be an integer >= 1, got {min_pts!r}.")
        if min_pts < 1:
            raise ValueError(f"min_pts must be >= 1, got {min_pts}.")
        epsilon_val = float(epsilon)
        if not np.isfinite(epsilon_val) or epsilon_val < 0.0:
            raise ValueError(f"epsilon must be finite and >= 0.0, got {epsilon!r}.")
        if isinstance(max_chunk_bytes, (bool, np.bool_)) or not isinstance(max_chunk_bytes, (int, np.integer)):
            raise ValueError(f"max_chunk_bytes must be a positive integer, got {max_chunk_bytes!r}.")
        if max_chunk_bytes < 1:
            raise ValueError(f"max_chunk_bytes must be >= 1, got {max_chunk_bytes}.")

        self.min_pts = int(min_pts)
        self.epsilon = epsilon_val
        self.max_chunk_bytes = int(max_chunk_bytes)

        self.X_train_: np.ndarray | None = None
        self.kdist_train_: np.ndarray | None = None
        self.neighborhoods_train_: list[np.ndarray] | None = None
        self.lrd_train_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray) -> "InductiveLOF":
        """Fit training k-distances, neighborhoods, and LRD values strictly on X_train."""
        X_tr = validate_input(X_train)
        n_train = X_tr.shape[0]
        if n_train <= self.min_pts:
            raise ValueError(
                f"X_train must have more than min_pts ({self.min_pts}) samples, got {n_train}."
            )

        D_train = pairwise_euclidean_distances(X_tr)
        kdist_train, neighborhoods_train = calculate_minpts_neighborhoods(
            D_train, min_pts=self.min_pts
        )
        reach_dist_train = calculate_reachability_distances(D_train, kdist_train)
        lrd_train = calculate_lrd_vectorized(
            neighborhoods_train, reach_dist_train, epsilon=self.epsilon
        )

        self.X_train_ = X_tr
        self.kdist_train_ = kdist_train
        self.neighborhoods_train_ = neighborhoods_train
        self.lrd_train_ = lrd_train
        return self

    def score_samples(self, X_eval: np.ndarray) -> np.ndarray:
        """
        Score unseen X_eval samples using only stored training statistics.

        Processes X_eval in row chunks so intermediate (chunk_rows, N_train)
        distance and reachability arrays remain bounded below max_chunk_bytes.
        """
        if (
            self.X_train_ is None
            or self.kdist_train_ is None
            or self.lrd_train_ is None
        ):
            raise RuntimeError("InductiveLOF must be fitted before calling score_samples.")

        X_ev = validate_input(X_eval)
        if X_ev.shape[1] != self.X_train_.shape[1]:
            raise ValueError(
                f"Feature count mismatch between X_eval ({X_ev.shape[1]}) "
                f"and fitted X_train ({self.X_train_.shape[1]})."
            )

        n_eval = X_ev.shape[0]
        n_train = self.X_train_.shape[0]
        # Each chunk row allocates D_chunk and reach_chunk in float64 (~16 bytes/entry).
        bytes_per_row = n_train * 16
        chunk_rows = max(1, self.max_chunk_bytes // bytes_per_row)

        lof_scores = np.empty(n_eval, dtype=np.float64)
        k_idx = self.min_pts - 1

        for start in range(0, n_eval, chunk_rows):
            end = min(start + chunk_rows, n_eval)
            D_chunk = pairwise_euclidean_distances_between(X_ev[start:end], self.X_train_)

            kdist_eval = np.partition(D_chunk, kth=k_idx, axis=1)[:, k_idx]
            neighbor_mask = D_chunk <= kdist_eval[:, np.newaxis]
            counts = np.sum(neighbor_mask, axis=1)

            reach_chunk = np.maximum(D_chunk, self.kdist_train_[np.newaxis, :])
            sum_reach = np.sum(np.where(neighbor_mask, reach_chunk, 0.0), axis=1)
            lrd_eval = 1.0 / ((sum_reach / counts) + self.epsilon)

            sum_lrd_neighbors = np.sum(
                np.where(neighbor_mask, self.lrd_train_[np.newaxis, :], 0.0), axis=1
            )
            lof_scores[start:end] = sum_lrd_neighbors / (counts * lrd_eval)

        return lof_scores
