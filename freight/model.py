"""A robust linear model for trends, plus trees for lane detail."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from freight.features import lane_curve, lane_features, time_features

# Log error above which a training price is treated as a typing mistake (about 28%).
# Normal loads are within 12% of the expected price. Mistakes are over double or under half of it.
BAD_PRICE = 0.25

TREE_SETTINGS = {
    "objective": "mae",
    "learning_rate": 0.04,
    "num_leaves": 31,
    "min_child_samples": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": 1,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}
TREE_ROUNDS = 600


def log_rate_per_mile(frame: pd.DataFrame) -> pd.Series:
    return np.log(frame["posted_rate"] / frame["distance"])


def fit_linear(features: pd.DataFrame, target: pd.Series):
    # Huber loss limits the pull of the wrong prices.
    model = make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000))
    return model.fit(features, target)


def trend_features(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([time_features(frame), lane_curve(frame)], axis=1)


def is_bad_price(frame: pd.DataFrame) -> pd.Series:
    """Labelled rows whose price is far from what similar loads cost."""
    features, target = trend_features(frame), log_rate_per_mile(frame)
    error = target - fit_linear(features, target).predict(features)
    return error.abs() > BAD_PRICE


class RateModel:
    """Predicts the log of dollars per mile, then multiplies by the distance.

    Trees cannot predict beyond the dates they were trained on, so everything that depends on the
    date goes through the linear model. The trees only correct what it misses about the lane.

    without and extra let backtest.py test the feature choices: without removes trend features,
    extra gives the trees more input columns.
    """

    def __init__(self, without: tuple[str, ...] = (), extra: tuple[str, ...] = ()) -> None:
        self.without = list(without)
        self.extra = list(extra)

    def _trend(self, frame: pd.DataFrame) -> pd.DataFrame:
        return trend_features(frame).drop(columns=self.without)

    def _lane(self, frame: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([lane_features(frame), frame[self.extra]], axis=1)

    def fit(self, frame: pd.DataFrame) -> "RateModel":
        frame = frame[~is_bad_price(frame)]
        target = log_rate_per_mile(frame)
        self.linear = fit_linear(self._trend(frame), target)
        left_over = target - self.linear.predict(self._trend(frame))
        labels = lgb.Dataset(self._lane(frame), left_over)
        self.trees = lgb.train(TREE_SETTINGS, labels, TREE_ROUNDS)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        log_rate = self.linear.predict(self._trend(frame)) + self.trees.predict(self._lane(frame))
        return np.exp(log_rate) * frame["distance"].to_numpy()
