
import numpy as np
import pytest

from baselines.pca_recon import (
    PCAReconstructionBaseline,
    make_pca_scorer,
)

from src.evaluator import evaluate_model


def test_known_reconstruction_errors():
    X_train = np.array([
        [-2.0, 0.0],
        [-1.0, 0.0],
        [1.0, 0.0],
        [2.0, 0.0],
    ])

    X_eval = np.array([
        [0.0, 0.0],
        [0.0, 3.0],
        [5.0, 4.0],
    ])

    model = PCAReconstructionBaseline(n_components=1)
    model.fit(X_train)

    scores = model.score_samples(X_eval)

    np.testing.assert_allclose(
        scores, [0.0, 9.0, 16.0], atol=1e-10
    )


def test_pca_uses_training_reference():
    X_train = np.array([
        [-2.0, 4.0],
        [0.0, 4.0],
        [2.0, 4.0],
    ])

    X_eval = np.array([[1.0, 7.0]])

    model = PCAReconstructionBaseline(n_components=1)
    model.fit(X_train)

    np.testing.assert_allclose(
        model.score_samples(X_eval), [9.0], atol=1e-10
    )


def test_scores_increase_for_off_subspace_points():
    X_train = np.array([
        [-2.0, 0.0],
        [0.0, 0.0],
        [2.0, 0.0],
    ])

    X_eval = np.array([
        [1.0, 0.0],
        [1.0, 5.0],
    ])

    model = PCAReconstructionBaseline(n_components=1)
    model.fit(X_train)

    scores = model.score_samples(X_eval)

    assert scores[1] > scores[0]
    assert np.all(scores >= 0)


def test_scoring_before_fitting():
    model = PCAReconstructionBaseline(n_components=1)

    with pytest.raises(RuntimeError):
        model.score_samples(np.array([[1.0, 2.0]]))


@pytest.mark.parametrize("n_components", [0, -1, 1.5, True])
def test_invalid_n_components(n_components):
    with pytest.raises(ValueError):
        PCAReconstructionBaseline(n_components=n_components)


def test_components_equal_feature_count():
    X_train = np.array([
        [0.0, 1.0],
        [1.0, 2.0],
        [2.0, 3.0],
    ])

    with pytest.raises(ValueError):
        PCAReconstructionBaseline(n_components=2).fit(X_train)


def test_components_exceed_training_samples():
    X_train = np.array([
        [0.0, 1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0, 4.0],
    ])

    with pytest.raises(ValueError):
        PCAReconstructionBaseline(n_components=3).fit(X_train)


def test_feature_dimension_mismatch():
    X_train = np.array([
        [0.0, 1.0],
        [1.0, 2.0],
        [2.0, 3.0],
    ])

    model = PCAReconstructionBaseline(n_components=1).fit(X_train)

    with pytest.raises(ValueError):
        model.score_samples(np.array([[1.0, 2.0, 3.0]]))


def test_pca_scorer_matches_class():
    X_train = np.array([
        [-2.0, 0.0],
        [0.0, 0.0],
        [2.0, 0.0],
    ])

    X_eval = np.array([
        [0.0, 1.0],
        [0.0, 4.0],
    ])

    model = PCAReconstructionBaseline(n_components=1).fit(X_train)
    expected = model.score_samples(X_eval)

    scorer = make_pca_scorer(n_components=1)
    actual = scorer(X_train, X_eval)

    np.testing.assert_allclose(actual, expected)


def test_pca_evaluator_integration():
    X_train = np.array([
        [-2.0, 0.0],
        [-1.0, 0.0],
        [1.0, 0.0],
        [2.0, 0.0],
    ])

    X_eval = np.array([
        [0.0, 0.0],
        [1.0, 1.0],
        [2.0, 4.0],
    ])

    y_eval = np.array([0, 0, 1])

    results = evaluate_model(
        make_pca_scorer(n_components=1),
        X_train,
        X_eval,
        y_eval,
    )

    assert results["ap"] == pytest.approx(1.0)
    assert results["roc_auc"] == pytest.approx(1.0)
    assert results["precision_at_n"] == pytest.approx(1.0)
