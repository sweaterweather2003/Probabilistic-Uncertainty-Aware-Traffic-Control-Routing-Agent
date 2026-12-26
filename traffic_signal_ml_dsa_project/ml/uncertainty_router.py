from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class TrafficForecastRouter:
    """Probabilistic router for cheap versus reference traffic forecasts."""

    def __init__(
        self,
        feature_names=None,
        threshold=0.6,
        model=None,
    ):
        self.feature_names = (
            tuple(feature_names) if feature_names is not None else None
        )
        self.threshold = float(threshold)
        self.model = model

    def _rows(self, features):
        rows = list(features)
        if not rows:
            raise ValueError("At least one feature row is required.")
        if self.feature_names is None:
            if not isinstance(rows[0], dict):
                raise ValueError(
                    "feature_names is required when feature rows are arrays."
                )
            self.feature_names = tuple(sorted(rows[0]))
        if isinstance(rows[0], dict):
            missing = [
                name for name in self.feature_names if name not in rows[0]
            ]
            if missing:
                raise ValueError(f"Missing feature names: {missing}")
            return np.asarray(
                [[row[name] for name in self.feature_names] for row in rows],
                dtype=float,
            )
        array = np.asarray(rows, dtype=float)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        return array

    def fit(self, features, labels):
        X = self._rows(features)
        y = np.asarray(labels, dtype=float)
        if X.shape[0] != len(y):
            raise ValueError("Features and labels must have the same length.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Features and labels must contain only finite values.")
        if np.any((y < 0) | (y > 1)):
            raise ValueError("Labels must be probabilities in [0, 1].")
        # The duplicated rows let probabilistic labels act as sample weights:
        # positive rows have weight y and negative rows have weight 1-y.
        X = np.vstack((X, X))
        binary = np.r_[np.ones(len(y)), np.zeros(len(y))]
        weights = np.r_[y, 1 - y]
        if weights[binary == 1].sum() <= 0 or weights[binary == 0].sum() <= 0:
            raise ValueError("Labels do not contain enough positive/negative mass.")

        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000),
        )
        self.model.fit(
            X,
            binary,
            logisticregression__sample_weight=weights,
        )
        return self

    def predict_probability(self, features):
        if self.model is None:
            raise RuntimeError("The traffic forecast router has not been fitted.")
        if isinstance(features, dict):
            rows = [features]
        else:
            rows = features
        X = self._rows(rows)
        return self.model.predict_proba(X)[:, 1]

    def should_escalate(self, features):
        probability = float(self.predict_probability(features)[0])
        return probability < self.threshold

    def set_threshold(self, threshold):
        threshold = float(threshold)
        if not 0 <= threshold <= 1:
            raise ValueError("The routing threshold must be in [0, 1].")
        self.threshold = threshold
        return self

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        router = joblib.load(path)
        if not isinstance(router, cls):
            raise TypeError(f"{path} does not contain a TrafficForecastRouter.")
        return router
