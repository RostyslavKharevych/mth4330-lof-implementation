
import numpy as np
from sklearn.neighbors import NearestNeighbors

from src.model.distances import validate_input


class KNNDistanceBaseline:
    """kNN-distance anomaly detector using Euclidean distance."""

    def __init__(self, k: int = 20):
        if (
            isinstance(k, (bool, np.bool_))
            or not isinstance(k, (int, np.integer))
            or k < 1
        ):
            raise ValueError("k must be a positive integer.")

        self.k = int(k)
        self._model = None

    def fit(self, X_train: np.ndarray):
        """Fit the nearest-neighbor search on training observations."""
        X_train = validate_input(X_train)

        if self.k > X_train.shape[0]:
            raise ValueError("k cannot exceed the training sample count.")

        self._model = NearestNeighbors(
            n_neighbors=self.k,
            metric="euclidean"
        )
        self._model.fit(X_train)

        return self

    def score_samples(self, X_query: np.ndarray) -> np.ndarray:
        """Return k-th nearest training-neighbor distances."""
        if self._model is None:
            raise RuntimeError("Model must be fitted before scoring.")

        X_query = validate_input(X_query)

        if X_query.shape[1] != self._model.n_features_in_:
            raise ValueError("Query feature count does not match training.")

        distances, _ = self._model.kneighbors(
            X_query,
            n_neighbors=self.k
        )

        return distances[:, -1]


def make_knn_scorer(k: int = 20):
    """Create a kNN-distance scorer for the shared evaluator."""

    def _score(
        X_train: np.ndarray,
        X_eval: np.ndarray
    ) -> np.ndarray:
        model = KNNDistanceBaseline(k=k)
        model.fit(X_train)

        return model.score_samples(X_eval)

    return _score