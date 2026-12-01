
import numpy as np
import pytest

from baselines.knn_distance import (
    KNNDistanceBaseline,
    make_knn_scorer,
)

from src.evaluator import evaluate_model


def test_known_knn_distances():
    X_train = np.array([[0.0], [2.0], [5.0]])
    X_query = np.array([[1.0], [4.0], [10.0]])

    model = KNNDistanceBaseline(k=2).fit(X_train)
    scores = model.score_samples(X_query)

    np.testing.assert_allclose(scores, [1.0, 2.0, 8.0])


def test_duplicate_training_observations():
    X_train = np.array([[0.0], [0.0], [4.0]])
    X_query = np.array([[0.0]])

    model = KNNDistanceBaseline(k=2).fit(X_train)

    np.testing.assert_allclose(model.score_samples(X_query), [0.0])


def test_scores_increase_for_isolated_points():
    X_train = np.array([[0.0], [1.0], [2.0]])
    X_query = np.array([[1.5], [20.0]])

    model = KNNDistanceBaseline(k=2).fit(X_train)
    scores = model.score_samples(X_query)

    assert scores[1] > scores[0]


def test_scoring_before_fitting():
    model = KNNDistanceBaseline(k=2)

    with pytest.raises(RuntimeError):
        model.score_samples(np.array([[1.0]]))


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        KNNDistanceBaseline(k=k)


def test_k_exceeds_training_size():
    model = KNNDistanceBaseline(k=4)

    with pytest.raises(ValueError):
        model.fit(np.array([[0.0], [1.0], [2.0]]))


def test_feature_dimension_mismatch():
    model = KNNDistanceBaseline(k=1).fit(
        np.array([[0.0], [1.0]])
    )

    with pytest.raises(ValueError):
        model.score_samples(np.array([[1.0, 2.0]]))


def test_knn_scorer_matches_class():
    X_train = np.array([[0.0], [2.0], [5.0]])
    X_eval = np.array([[1.0], [4.0], [10.0]])

    model = KNNDistanceBaseline(k=2).fit(X_train)
    expected = model.score_samples(X_eval)

    scorer = make_knn_scorer(k=2)
    actual = scorer(X_train, X_eval)

    np.testing.assert_allclose(actual, expected)


def test_knn_evaluator_integration():
    X_train = np.array([[0.0], [2.0], [5.0]])
    X_eval = np.array([[1.0], [4.0], [10.0]])
    y_eval = np.array([0, 0, 1])

    scorer = make_knn_scorer(k=2)

    results = evaluate_model(
        scorer,
        X_train,
        X_eval,
        y_eval
    )

    assert results["ap"] == pytest.approx(1.0)
    assert results["roc_auc"] == pytest.approx(1.0)
    assert results["precision_at_n"] == pytest.approx(1.0)
