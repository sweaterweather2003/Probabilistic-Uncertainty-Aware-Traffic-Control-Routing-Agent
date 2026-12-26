import numpy as np
from sklearn.ensemble import RandomForestRegressor


class HistoricalAverage:
    def fit(self, features, targets):
        self.v = float(np.mean(targets))
        return self

    def predict(self, features):
        return np.full(len(features), self.v)

    def predict_online(self, features):
        return self.v


class RandomForest:
    def __init__(self):
        self.m = RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=4,
            max_features=0.8,
            max_samples=0.8,
            n_jobs=1,
            random_state=42,
        )

    def fit(self, features, targets):
        self.m.fit(features, targets)
        return self

    def predict(self, features):
        return self.m.predict(features)

    def predict_online(self, features):
        values = np.asarray(features).reshape(1, -1)
        return float(self.m.predict(values)[0])


class XGBoost:
    def __init__(self):
        from xgboost import XGBRegressor

        self.m = XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.03,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=2.0,
            objective="reg:squarederror",
            random_state=42,
        )

    def fit(self, features, targets):
        self.m.fit(features, targets)
        return self

    def predict(self, features):
        return self.m.predict(features)

    def predict_online(self, features):
        values = np.asarray(features).reshape(1, -1)
        return float(self.m.predict(values)[0])


def make_model(name, lookback=12):
    if name == "historical_average":
        return HistoricalAverage()
    if name == "random_forest":
        return RandomForest()
    if name == "xgboost":
        return XGBoost()
    if name in ("lstm", "gru"):
        raise ImportError(
            "LSTM/GRU are included as research extensions; install tensorflow "
            "and add a Keras sequence model before running them."
        )
    raise ValueError(name)
