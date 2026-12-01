
import numpy as np
from sklearn.decomposition import PCA

from src.model.distances import validate_input


class PCAReconstructionBaseline:
    """Anomaly detector using PCA reconstruction error."""

    def __init__(self, n_components: int = 2):
        if (
            isinstance(n_components, (bool, np.bool_))
            or not isinstance(n_components, (int, np.integer))
            or n_components < 1
        ):
            raise ValueError("n_components must be a positive integer.")

        self.n_components = int(n_components)
        self._model = None

    def fit(self, X_train: np.ndarray):
        """Fit PCA using only training observations."""
        X_train = validate_input(X_train)

        n_samples, n_features = X_train.shape

        if self.n_components >= n_features:
            raise ValueError(
                "n_components must be smaller than the feature count."
            )

        if self.n_components > n_samples:
            raise ValueError(
                "n_components cannot exceed the training sample count."
            )

        self._model = PCA(
            n_components=self.n_components,
            svd_solver="full"
        )

        self._model.fit(X_train)
        return self

    def score_samples(self, X_query: np.ndarray) -> np.ndarray:
        """Return squared reconstruction error for each observation."""
        if self._model is None:
            raise RuntimeError("Model must be fitted before scoring.")

        X_query = validate_input(X_query)

        if X_query.shape[1] != self._model.n_features_in_:
            raise ValueError(
                "Query feature count does not match training."
            )

        projected = self._model.transform(X_query)
        reconstructed = self._model.inverse_transform(projected)

        residuals = X_query - reconstructed
        return np.sum(residuals ** 2, axis=1)


def make_pca_scorer(n_components: int = 2):
    """Create a PCA scorer compatible with the shared evaluator."""

    def _score(
        X_train: np.ndarray,
        X_eval: np.ndarray
    ) -> np.ndarray:
        model = PCAReconstructionBaseline(
            n_components=n_components
        )
        model.fit(X_train)
        return model.score_samples(X_eval)

    return _score
