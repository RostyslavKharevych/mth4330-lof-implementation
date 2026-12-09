import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr
from sklearn.neighbors import LocalOutlierFactor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluator import make_lof_scorer
from src.model.distances import pairwise_euclidean_distances
from src.model.lrd import calculate_lrd_loops, calculate_lrd_vectorized
from src.model.lof import InductiveLOF, calculate_lof_iterative, calculate_lof_vectorized
from src.model.neighborhoods import calculate_minpts_neighborhoods
from src.model.reachability import calculate_reachability_distances


def compute_temporary_lof_inputs(
    X: np.ndarray, min_pts: int
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]:
    """
    Temporary helper computing pairwise distances, k-distance,
    boundary-tie-inclusive neighborhoods, and reachability distances.

    Args:
        X: Data matrix of shape (N, d).
        min_pts: Neighborhood size parameter (MinPts), 1 <= min_pts < N.

    Returns:
        D: Pairwise Euclidean distance matrix of shape (N, N).
        kdist: k-distance array of shape (N,).
        neighborhoods: List of N 1D integer arrays where
                       N[i] = {j != i : D[i, j] <= kdist[i]}.
        reach_dist: Reachability distance matrix of shape (N, N) where
                    reach_dist[p, o] = max(kdist[o], D[p, o]).
    """
    n_points = X.shape[0]
    if not (1 <= min_pts < n_points):
        raise ValueError(f"min_pts must satisfy 1 <= min_pts < N (got min_pts={min_pts}, N={n_points}).")

    D = cdist(X, X, metric="euclidean")
    np.fill_diagonal(D, 0.0)

    kdist = np.empty(n_points, dtype=float)
    neighborhoods: list[np.ndarray] = []

    all_indices = np.arange(n_points)
    for i in range(n_points):
        other_mask = all_indices != i
        other_indices = all_indices[other_mask]
        other_dists = D[i, other_mask]

        sorted_dists = np.sort(other_dists)
        k_distance_i = sorted_dists[min_pts - 1]
        kdist[i] = k_distance_i

        neighbor_indices = other_indices[other_dists <= k_distance_i]
        # Order neighbors deterministically by distance then index
        order = np.lexsort((neighbor_indices, D[i, neighbor_indices]))
        neighborhoods.append(neighbor_indices[order])

    reach_dist = np.maximum(kdist[np.newaxis, :], D)
    return D, kdist, neighborhoods, reach_dist


def _make_varying_density_dataset(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create a synthetic 2D dataset with a dense cluster, a sparse cluster,
    and injected local/global outliers without distance ties.
    """
    rng = np.random.default_rng(seed)

    dense_cluster = rng.normal(loc=(0.0, 0.0), scale=0.15, size=(60, 2))
    sparse_cluster = rng.normal(loc=(15.0, 15.0), scale=2.5, size=(60, 2))

    # Local outliers near the dense cluster + distant outliers
    outliers = np.array(
        [
            [1.6, 1.4],
            [-1.5, 1.3],
            [1.8, -1.2],
            [27.5, 26.0],
            [-7.5, 19.0],
        ],
        dtype=float,
    )

    X = np.vstack([dense_cluster, sparse_cluster, outliers])
    n_inliers = len(dense_cluster) + len(sparse_cluster)
    inlier_mask = np.zeros(len(X), dtype=bool)
    inlier_mask[:n_inliers] = True
    outlier_mask = ~inlier_mask
    return X, inlier_mask, outlier_mask


def _make_tied_dataset(seed: int = 7) -> np.ndarray:
    """
    Create a varying-density dataset with localized boundary distance ties
    plus injected outliers.
    """
    rng = np.random.default_rng(seed)

    # Isolated small square sub-cluster creates exact boundary ties at kdist for min_pts=3
    square = np.array(
        [
            [-6.0, -6.0],
            [-5.0, -6.0],
            [-6.0, -5.0],
            [-5.0, -5.0],
            [-5.5, -5.5],
        ],
        dtype=float,
    )
    dense_cluster = rng.normal(loc=(0.5, 0.5), scale=0.3, size=(45, 2))
    sparse_cluster = rng.normal(loc=(20.0, 20.0), scale=2.2, size=(45, 2))
    outliers = np.array(
        [
            [5.0, 5.0],
            [-4.0, 3.5],
            [31.0, 30.0],
        ],
        dtype=float,
    )
    return np.vstack([square, dense_cluster, sparse_cluster, outliers])


def _make_lattice_dataset(seed: int = 11) -> tuple[np.ndarray, int]:
    """
    Create a 6x6 integer lattice cluster alongside a sparse cluster and outliers,
    producing widespread boundary distance ties.
    """
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(6, dtype=float), np.arange(6, dtype=float))
    grid_cluster = np.column_stack([gx.ravel(), gy.ravel()])
    sparse_cluster = rng.normal(loc=(20.0, 20.0), scale=2.0, size=(35, 2))
    outliers = np.array(
        [
            [8.0, 8.0],
            [-3.5, 2.5],
            [30.0, 30.0],
        ],
        dtype=float,
    )
    X = np.vstack([grid_cluster, sparse_cluster, outliers])
    return X, len(outliers)


@pytest.mark.parametrize("min_pts", [5, 10, 20])
def test_tie_free_parity_with_sklearn(min_pts: int) -> None:
    X, inlier_mask, outlier_mask = _make_varying_density_dataset()
    _, _, neighborhoods, reach_dist = compute_temporary_lof_inputs(X, min_pts)

    # Confirm no distance ties occurred so neighborhood size equals min_pts everywhere
    assert all(len(neighbors) == min_pts for neighbors in neighborhoods)
    rect_neighborhoods = np.vstack(neighborhoods)

    sklearn_model = LocalOutlierFactor(n_neighbors=min_pts, metric="euclidean")
    sklearn_model.fit(X)
    sklearn_lrd = sklearn_model._lrd
    sklearn_lof = -sklearn_model.negative_outlier_factor_

    for neighborhood_arg in (rect_neighborhoods, neighborhoods):
        lrd_loops = calculate_lrd_loops(neighborhood_arg, reach_dist)
        lrd_vec = calculate_lrd_vectorized(neighborhood_arg, reach_dist)
        assert np.allclose(lrd_loops, lrd_vec, atol=1e-12, rtol=1e-12)
        assert np.allclose(lrd_vec, sklearn_lrd, atol=1e-10, rtol=0.0)

        lof_loops = calculate_lof_iterative(neighborhood_arg, lrd_loops)
        lof_vec = calculate_lof_vectorized(neighborhood_arg, lrd_vec)
        assert np.allclose(lof_loops, lof_vec, atol=1e-12, rtol=1e-12)

        max_abs_diff = float(np.max(np.abs(lof_vec - sklearn_lof)))
        assert max_abs_diff <= 1e-10

        pearson_corr = float(pearsonr(lof_vec, sklearn_lof).statistic)
        spearman_corr = float(spearmanr(lof_vec, sklearn_lof).statistic)
        assert pearson_corr >= 0.999
        assert spearman_corr >= 0.999

        # Injected local/global outliers should score distinctly higher than cluster cores
        assert np.min(lof_vec[outlier_mask]) > np.median(lof_vec[inlier_mask])
        assert np.min(lof_vec[outlier_mask]) > 1.5


def test_boundary_ties_correlation_with_sklearn() -> None:
    min_pts = 3
    X = _make_tied_dataset()
    _, _, neighborhoods, reach_dist = compute_temporary_lof_inputs(X, min_pts)

    # Confirm boundary ties produced variable-length neighborhoods > min_pts
    assert any(len(neighbors) > min_pts for neighbors in neighborhoods)

    lrd_loops = calculate_lrd_loops(neighborhoods, reach_dist)
    lrd_vec = calculate_lrd_vectorized(neighborhoods, reach_dist)
    assert np.allclose(lrd_loops, lrd_vec, atol=1e-12, rtol=1e-12)

    lof_loops = calculate_lof_iterative(neighborhoods, lrd_loops)
    lof_vec = calculate_lof_vectorized(neighborhoods, lrd_vec)
    assert np.allclose(lof_loops, lof_vec, atol=1e-12, rtol=1e-12)

    sklearn_model = LocalOutlierFactor(n_neighbors=min_pts, metric="euclidean")
    sklearn_model.fit(X)
    sklearn_lof = -sklearn_model.negative_outlier_factor_

    pearson_corr = float(pearsonr(lof_vec, sklearn_lof).statistic)
    spearman_corr = float(spearmanr(lof_vec, sklearn_lof).statistic)
    assert pearson_corr >= 0.999
    assert spearman_corr >= 0.999


def test_lattice_ties_outlier_ranking() -> None:
    min_pts = 4
    X, n_outliers = _make_lattice_dataset()
    _, _, neighborhoods, reach_dist = compute_temporary_lof_inputs(X, min_pts)

    assert any(len(neighbors) > min_pts for neighbors in neighborhoods)

    lrd_loops = calculate_lrd_loops(neighborhoods, reach_dist)
    lrd_vec = calculate_lrd_vectorized(neighborhoods, reach_dist)
    assert np.allclose(lrd_loops, lrd_vec, atol=1e-12, rtol=1e-12)

    lof_loops = calculate_lof_iterative(neighborhoods, lrd_loops)
    lof_vec = calculate_lof_vectorized(neighborhoods, lrd_vec)
    assert np.allclose(lof_loops, lof_vec, atol=1e-12, rtol=1e-12)

    sklearn_model = LocalOutlierFactor(n_neighbors=min_pts, metric="euclidean")
    sklearn_model.fit(X)
    sklearn_lof = -sklearn_model.negative_outlier_factor_

    assert float(pearsonr(lof_vec, sklearn_lof).statistic) >= 0.999
    expected_outlier_indices = set(range(len(X) - n_outliers, len(X)))
    assert set(np.argsort(lof_vec)[-n_outliers:]) == expected_outlier_indices


def test_duplicate_coordinates_zero_reachability_edge_case() -> None:
    """
    When > MinPts points share identical coordinates, kdist == 0 and reach_dist == 0
    within that cluster (S[i] == 0 and S[j] == 0 for all neighbors j).
    Epsilon stabilization must prevent division by zero and enforce LOF(p) == 1.0.
    """
    min_pts = 4
    n_duplicates = 7  # strictly > min_pts + 1 so k-neighbors are all identical

    rng = np.random.default_rng(123)
    duplicates = np.tile([0.0, 0.0], (n_duplicates, 1))
    other_cluster = rng.normal(loc=(10.0, 10.0), scale=0.5, size=(25, 2))
    X = np.vstack([duplicates, other_cluster])

    _, kdist, neighborhoods, reach_dist = compute_temporary_lof_inputs(X, min_pts)

    for i in range(n_duplicates):
        assert kdist[i] == 0.0
        assert len(neighborhoods[i]) == n_duplicates - 1
        sum_reach_i = float(np.sum(reach_dist[i, neighborhoods[i]]))
        assert sum_reach_i == 0.0
        for j in neighborhoods[i]:
            assert float(np.sum(reach_dist[j, neighborhoods[j]])) == 0.0

    epsilon = 1e-10
    lrd_loops = calculate_lrd_loops(neighborhoods, reach_dist, epsilon=epsilon)
    lrd_vec = calculate_lrd_vectorized(neighborhoods, reach_dist, epsilon=epsilon)
    assert np.all(np.isfinite(lrd_loops))
    assert np.all(np.isfinite(lrd_vec))
    assert np.allclose(lrd_loops[:n_duplicates], 1.0 / epsilon, atol=0.0, rtol=1e-12)
    assert np.allclose(lrd_vec[:n_duplicates], 1.0 / epsilon, atol=0.0, rtol=1e-12)

    lof_loops = calculate_lof_iterative(neighborhoods, lrd_loops)
    lof_vec = calculate_lof_vectorized(neighborhoods, lrd_vec)
    assert np.all(np.isfinite(lof_loops))
    assert np.all(np.isfinite(lof_vec))
    assert np.allclose(lof_loops[:n_duplicates], 1.0, atol=1e-12, rtol=0.0)
    assert np.allclose(lof_vec[:n_duplicates], 1.0, atol=1e-12, rtol=0.0)


def test_all_identical_coordinates_rectangular_and_ragged() -> None:
    min_pts = 4
    n_points = 8
    X = np.tile([3.25, -1.5], (n_points, 1))

    _, kdist, neighborhoods, reach_dist = compute_temporary_lof_inputs(X, min_pts)
    assert np.all(kdist == 0.0)
    assert np.all(reach_dist == 0.0)

    rect_neighborhoods = np.vstack(neighborhoods)
    assert rect_neighborhoods.shape == (n_points, n_points - 1)

    epsilon = 1e-10
    for neighborhood_arg in (rect_neighborhoods, neighborhoods):
        lrd_loops = calculate_lrd_loops(neighborhood_arg, reach_dist, epsilon=epsilon)
        lrd_vec = calculate_lrd_vectorized(neighborhood_arg, reach_dist, epsilon=epsilon)
        assert np.allclose(lrd_loops, 1.0 / epsilon, atol=0.0, rtol=1e-12)
        assert np.allclose(lrd_vec, 1.0 / epsilon, atol=0.0, rtol=1e-12)

        lof_loops = calculate_lof_iterative(neighborhood_arg, lrd_loops)
        lof_vec = calculate_lof_vectorized(neighborhood_arg, lrd_vec)
        assert np.allclose(lof_loops, 1.0, atol=1e-12, rtol=0.0)
        assert np.allclose(lof_vec, 1.0, atol=1e-12, rtol=0.0)


def test_empty_and_zero_neighbor_validation() -> None:
    empty_rect = np.empty((0, 3), dtype=np.intp)
    empty_reach = np.empty((0, 0), dtype=float)
    empty_lrd = np.empty(0, dtype=float)

    assert calculate_lrd_loops(empty_rect, empty_reach).shape == (0,)
    assert calculate_lrd_vectorized(empty_rect, empty_reach).shape == (0,)
    assert calculate_lof_iterative(empty_rect, empty_lrd).shape == (0,)
    assert calculate_lof_vectorized(empty_rect, empty_lrd).shape == (0,)

    with pytest.raises(ValueError):
        calculate_lrd_vectorized([np.array([1]), np.array([], dtype=np.intp)], np.zeros((2, 2)))

    with pytest.raises(ValueError):
        calculate_lof_vectorized(np.empty((2, 0), dtype=np.intp), np.ones(2))


@pytest.mark.parametrize("min_pts", [5, 10, 20])
def test_upstream_pipeline_parity_with_sklearn(min_pts: int) -> None:
    """
    Verify the full 4-step pipeline (distances -> neighborhoods -> reachability -> lrd -> lof)
    matches sklearn.neighbors.LocalOutlierFactor on tie-free varying-density data.
    """
    X, inlier_mask, outlier_mask = _make_varying_density_dataset()

    D = pairwise_euclidean_distances(X)
    kdist, neighborhoods = calculate_minpts_neighborhoods(D, min_pts=min_pts)
    reach_dist = calculate_reachability_distances(D, kdist)

    assert all(len(neighbors) == min_pts for neighbors in neighborhoods)

    lrd = calculate_lrd_vectorized(neighborhoods, reach_dist)
    lof_scores = calculate_lof_vectorized(neighborhoods, lrd)

    sklearn_model = LocalOutlierFactor(n_neighbors=min_pts, metric="euclidean")
    sklearn_model.fit(X)
    sklearn_lof = -sklearn_model.negative_outlier_factor_

    assert float(np.max(np.abs(lof_scores - sklearn_lof))) <= 1e-10
    assert float(pearsonr(lof_scores, sklearn_lof).statistic) >= 0.999
    assert float(spearmanr(lof_scores, sklearn_lof).statistic) >= 0.999
    assert np.min(lof_scores[outlier_mask]) > np.median(lof_scores[inlier_mask])


def test_inductive_hand_calculated_exact_3_0() -> None:
    """
    Professor You's exact hand-calculated inductive LOF test case:
    Unscaled X_train = [[0.0], [1.0], [3.0], [7.0]], k = 2, X_test = [[15.0]] -> 3.0.
    """
    X_train = np.array([[0.0], [1.0], [3.0], [7.0]], dtype=np.float64)
    X_test = np.array([[15.0]], dtype=np.float64)

    # Exact unsmoothed formula (epsilon=0.0) matches 3.0 to machine precision
    exact_score = InductiveLOF(min_pts=2, epsilon=0.0).fit(X_train).score_samples(X_test)
    assert exact_score.shape == (1,)
    assert abs(float(exact_score[0]) - 3.0) <= 1e-12

    # With epsilon=1e-10 stabilizer, matches -sklearn.score_samples to <= 1e-12 and 3.0 to <= 1e-10
    stabilized_score = make_lof_scorer(min_pts=2, novelty=True)(X_train, X_test)
    sk_model = LocalOutlierFactor(n_neighbors=2, metric="euclidean", novelty=True).fit(X_train)
    sk_score = -sk_model.score_samples(X_test)
    assert abs(float(stabilized_score[0]) - float(sk_score[0])) <= 1e-12
    assert abs(float(stabilized_score[0]) - 3.0) <= 1e-10


@pytest.mark.parametrize("min_pts", [5, 10, 20])
def test_inductive_novelty_parity_with_sklearn(min_pts: int) -> None:
    """
    Verify inductive (novelty=True) LOF matches -sklearn.score_samples within <= 1e-10
    on tie-free varying-density splits across min_pts in {5, 10, 20}, including chunking.
    """
    rng = np.random.default_rng(100 + min_pts)
    X_train = np.vstack(
        [
            rng.normal(loc=(0.0, 0.0), scale=0.15, size=(60, 2)),
            rng.normal(loc=(15.0, 15.0), scale=2.5, size=(60, 2)),
        ]
    )
    X_eval_inliers = np.vstack(
        [
            rng.normal(loc=(0.0, 0.0), scale=0.15, size=(25, 2)),
            rng.normal(loc=(15.0, 15.0), scale=2.5, size=(25, 2)),
        ]
    )
    X_eval_outliers = np.array(
        [
            [1.6, 1.4],
            [-1.5, 1.3],
            [1.8, -1.2],
            [27.5, 26.0],
            [-7.5, 19.0],
        ],
        dtype=np.float64,
    )
    X_eval = np.vstack([X_eval_inliers, X_eval_outliers])

    our_scores = make_lof_scorer(min_pts=min_pts, novelty=True)(X_train, X_eval)
    chunked_scores = make_lof_scorer(
        min_pts=min_pts, novelty=True, max_chunk_bytes=256
    )(X_train, X_eval)

    sk_model = LocalOutlierFactor(
        n_neighbors=min_pts, metric="euclidean", novelty=True
    ).fit(X_train)
    sklearn_scores = -sk_model.score_samples(X_eval)

    assert np.allclose(our_scores, chunked_scores, atol=1e-12, rtol=0.0)
    assert float(np.max(np.abs(our_scores - sklearn_scores))) <= 1e-10
    assert float(pearsonr(our_scores, sklearn_scores).statistic) >= 0.999
    assert float(spearmanr(our_scores, sklearn_scores).statistic) >= 0.999
    assert np.min(our_scores[-len(X_eval_outliers):]) > np.median(our_scores[:-len(X_eval_outliers)])


def test_inductive_boundary_ties_handling() -> None:
    """
    Verify inductive scoring includes all boundary-tied training neighbors (|N_k(p)| > k),
    remains permutation-invariant, and achieves high correlation & outlier ranking vs sklearn.
    """
    # Part 1: Explicit hand-verified boundary-tie neighbor expansion & permutation invariance
    X_train = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-2.0, 0.0],
            [0.0, -2.0],
            [2.0, 0.0],
            [0.0, 2.0],
            [10.0, 10.0],
            [11.0, 10.0],
            [10.0, 11.0],
        ],
        dtype=np.float64,
    )
    min_pts_tied = 3
    X_eval = np.array(
        [
            [0.0, 0.0],
            [0.5, 0.5],
            [10.5, 10.5],
            [25.0, 25.0],
        ],
        dtype=np.float64,
    )

    model = InductiveLOF(min_pts=min_pts_tied).fit(X_train)
    scores = model.score_samples(X_eval)

    # Permuting X_train order must produce identical scores
    perm = np.array([4, 0, 8, 2, 6, 1, 5, 3, 7])
    perm_scores = InductiveLOF(min_pts=min_pts_tied).fit(X_train[perm]).score_samples(X_eval)
    assert np.allclose(scores, perm_scores, atol=1e-12, rtol=0.0)

    # Hand-verify tie-inclusive neighbor count for (0, 0): 2 at d=1.0 + 4 at d=2.0 = 6 > min_pts=3
    D0 = np.linalg.norm(X_train - X_eval[0], axis=1)
    kdist0 = np.sort(D0)[min_pts_tied - 1]
    assert kdist0 == pytest.approx(2.0)
    tied_mask = D0 <= kdist0
    assert int(np.sum(tied_mask)) == 6
    reach0 = np.maximum(D0[tied_mask], model.kdist_train_[tied_mask])
    expected_lrd0 = 1.0 / (float(np.mean(reach0)) + 1e-10)
    expected_lof0 = float(np.sum(model.lrd_train_[tied_mask])) / (6.0 * expected_lrd0)
    assert scores[0] == pytest.approx(expected_lof0, abs=1e-12)
    assert float(scores[-1]) > float(np.max(scores[:-1]))

    # Part 2: Larger tied lattice + sparse cluster correlation & outlier detection vs sklearn
    rng = np.random.default_rng(19)
    gx, gy = np.meshgrid(np.arange(6, dtype=float), np.arange(6, dtype=float))
    X_lat_train = np.vstack([np.column_stack([gx.ravel(), gy.ravel()]), rng.normal(loc=(20.0, 20.0), scale=2.0, size=(35, 2))])
    X_lat_eval = np.vstack(
        [
            np.column_stack([gx.ravel(), gy.ravel()])[:12],
            rng.normal(loc=(20.0, 20.0), scale=2.0, size=(12, 2)),
            np.array([[8.0, 8.0], [-3.5, 2.5], [30.0, 30.0]], dtype=np.float64),
        ]
    )
    lat_scores = make_lof_scorer(min_pts=4, novelty=True)(X_lat_train, X_lat_eval)
    sk_lat = LocalOutlierFactor(n_neighbors=4, metric="euclidean", novelty=True).fit(X_lat_train)
    sk_lat_scores = -sk_lat.score_samples(X_lat_eval)

    assert float(pearsonr(lat_scores, sk_lat_scores).statistic) >= 0.999
    assert set(np.argsort(lat_scores)[-3:]) == {len(X_lat_eval) - 3, len(X_lat_eval) - 2, len(X_lat_eval) - 1}


def test_inductive_duplicate_points_yields_lof_one() -> None:
    """
    When X_eval coincides with > min_pts identical X_train points, kdist=0 and
    reach_dist=0; epsilon=1e-10 must prevent division by zero and return LOF == 1.0.
    """
    min_pts = 4
    n_duplicates = 7
    rng = np.random.default_rng(77)
    X_train = np.vstack(
        [
            np.tile([0.0, 0.0], (n_duplicates, 1)),
            rng.normal(loc=(10.0, 10.0), scale=0.5, size=(20, 2)),
        ]
    )
    X_eval = np.array([[0.0, 0.0], [10.0, 10.0], [25.0, 25.0]], dtype=np.float64)

    scores = make_lof_scorer(min_pts=min_pts, novelty=True, epsilon=1e-10)(X_train, X_eval)
    assert np.all(np.isfinite(scores))
    assert scores[0] == pytest.approx(1.0, abs=1e-12)
    assert scores[2] > scores[0]
