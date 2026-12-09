
import numpy as np
import pytest
from sklearn.ensemble import IsolationForest

from baselines.isolation_forest import (
    IsolationForestBaseline,
    make_isolation_forest_scorer,
)
from src.evaluator import evaluate_model


def training_data():
    return np.array([
        [x, y]
        for x in np.linspace(-1.0, 1.0, 12)
        for y in np.linspace(-1.0, 1.0, 12)
    ])


def test_scores_match_sklearn_reference():
    X_train = training_data()
    X_eval = np.array([[0.0, 0.0], [5.0, 5.0]])

    model = IsolationForestBaseline(
        n_estimators=40, max_samples=32, random_state=42
    ).fit(X_train)

    reference = IsolationForest(
        n_estimators=40,
        max_samples=32,
        contamination="auto",
        random_state=42,
    ).fit(X_train)

    np.testing.assert_allclose(
        model.score_samples(X_eval),
        -reference.score_samples(X_eval),
    )


def test_isolated_points_have_higher_scores():
    X_train = training_data()
    X_eval = np.array([[0.0, 0.0], [20.0, 20.0]])

    model = IsolationForestBaseline(random_state=42).fit(X_train)
    scores = model.score_samples(X_eval)

    assert scores[1] > scores[0]


def test_reproducibility():
    X_train = training_data()
    X_eval = np.array([[0.0, 0.0], [5.0, 5.0]])

    first = IsolationForestBaseline(random_state=42).fit(X_train)
    second = IsolationForestBaseline(random_state=42).fit(X_train)

    np.testing.assert_allclose(
        first.score_samples(X_eval),
        second.score_samples(X_eval),
    )


def test_query_batch_independence():
    X_train = training_data()
    model = IsolationForestBaseline(random_state=42).fit(X_train)

    single = model.score_samples(np.array([[5.0, 5.0]]))
    batch = model.score_samples(
        np.array([[0.0, 0.0], [5.0, 5.0], [-5.0, -5.0]])
    )

    np.testing.assert_allclose(single[0], batch[1])


def test_scoring_before_fitting():
    model = IsolationForestBaseline()

    with pytest.raises(RuntimeError):
        model.score_samples(np.array([[1.0, 2.0]]))


@pytest.mark.parametrize("n_estimators", [0, -1, 1.5, True])
def test_invalid_n_estimators(n_estimators):
    with pytest.raises(ValueError):
        IsolationForestBaseline(n_estimators=n_estimators)


@pytest.mark.parametrize("max_samples", [0, 1.5, True, "invalid"])
def test_invalid_max_samples(max_samples):
    with pytest.raises(ValueError):
        IsolationForestBaseline(max_samples=max_samples)


def test_feature_dimension_mismatch():
    model = IsolationForestBaseline().fit(training_data())

    with pytest.raises(ValueError):
        model.score_samples(np.array([[1.0, 2.0, 3.0]]))


def test_invalid_query_data():
    model = IsolationForestBaseline().fit(training_data())

    with pytest.raises(ValueError):
        model.score_samples(np.array([[np.nan, 2.0]]))


def test_scorer_matches_class():
    X_train = training_data()
    X_eval = np.array([[0.0, 0.0], [5.0, 5.0]])

    model = IsolationForestBaseline(random_state=42).fit(X_train)
    expected = model.score_samples(X_eval)

    scorer = make_isolation_forest_scorer(random_state=42)
    actual = scorer(X_train, X_eval)

    np.testing.assert_allclose(actual, expected)


def test_evaluator_integration():
    X_train = training_data()
    X_eval = np.array([
        [0.0, 0.0],
        [0.5, 0.5],
        [10.0, 10.0],
    ])
    y_eval = np.array([0, 0, 1])

    scorer = make_isolation_forest_scorer(random_state=42)

    results = evaluate_model(
        scorer,
        X_train,
        X_eval,
        y_eval,
    )

    assert set(results) == {"ap", "roc_auc", "precision_at_1pct", "precision_at_n"}
    assert all(0.0 <= value <= 1.0 for value in results.values())
