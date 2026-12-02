
import numpy as np
from sklearn.ensemble import IsolationForest

from src.model.distances import validate_input


class IsolationForestBaseline:
    """Isolation Forest anomaly detector."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: int | float | str = "auto",
        random_state: int = 42,
    ):
        if (
            isinstance(n_estimators, (bool, np.bool_))
            or not isinstance(n_estimators, (int, np.integer))
            or n_estimators < 1
        ):
            raise ValueError("n_estimators must be a positive integer.")

        if isinstance(max_samples, (bool, np.bool_)):
            raise ValueError("Invalid max_samples.")
        elif isinstance(max_samples, str):
            if max_samples != "auto":
                raise ValueError("max_samples must be 'auto', an int, or a float.")
        elif isinstance(max_samples, (int, np.integer)):
            if max_samples < 1:
                raise ValueError("Integer max_samples must be positive.")
        elif isinstance(max_samples, (float, np.floating)):
            if not 0 < max_samples <= 1:
                raise ValueError("Float max_samples must be in (0, 1].")
        else:
            raise ValueError("Invalid max_samples.")

        self.n_estimators = int(n_estimators)
        self.max_samples = max_samples
        self.random_state = random_state
        self._model = None

    def fit(self, X_train: np.ndarray):
        """Fit the forest using training observations only."""
        X_train = validate_input(X_train)

        model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination="auto",
            random_state=self.random_state,
        )

        model.fit(X_train)
        self._model = model
        return self

    def score_samples(self, X_query: np.ndarray) -> np.ndarray:
        """Return anomaly scores, with higher values more anomalous."""
        if self._model is None:
            raise RuntimeError("Model must be fitted before scoring.")

        X_query = validate_input(X_query)

        if X_query.shape[1] != self._model.n_features_in_:
            raise ValueError(
                "Query feature count does not match training."
            )

        return -self._model.score_samples(X_query)


def make_isolation_forest_scorer(
    n_estimators: int = 100,
    max_samples: int | float | str = "auto",
    random_state: int = 42,
):
    """Create an Isolation Forest scorer for the shared evaluator."""

    def _score(
        X_train: np.ndarray,
        X_eval: np.ndarray,
    ) -> np.ndarray:
        model = IsolationForestBaseline(
            n_estimators=n_estimators,
            max_samples=max_samples,
            random_state=random_state,
        )

        model.fit(X_train)
        return model.score_samples(X_eval)

    return _score
