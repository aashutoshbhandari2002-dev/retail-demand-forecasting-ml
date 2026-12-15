"""Baselines and machine-learning models behind one small interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor

from ml.forecasting.features import FEATURES

SEED = 42


class ForecastModel(ABC):
    name: str
    label: str
    is_baseline = False

    def __init__(self, **params: Any) -> None:
        self.params = params

    def fit(self, features: pd.DataFrame, target: np.ndarray) -> ForecastModel:
        return self

    @abstractmethod
    def _predict(self, features: pd.DataFrame) -> np.ndarray: ...

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Demand cannot be negative, so neither can a forecast."""
        return np.clip(self._predict(features), 0, None)


class Naive(ForecastModel):
    """Every future week repeats the last completed week."""

    name, label, is_baseline = "naive", "Naive (last week)", True

    def _predict(self, features: pd.DataFrame) -> np.ndarray:
        return features["lag_1"].to_numpy(dtype=float)


class SeasonalNaive(ForecastModel):
    """Repeat the same week last year, or last week for products without a year of data."""

    name, label, is_baseline = "seasonal_naive", "Seasonal naive (same week last year)", True

    def _predict(self, features: pd.DataFrame) -> np.ndarray:
        return features["same_week_last_year"].fillna(features["lag_1"]).to_numpy(dtype=float)


class MovingAverage(ForecastModel):
    """Mean of the last eight weeks: a simple baseline that is hard to beat."""

    name, label, is_baseline = "moving_average", "Moving average (8 weeks)", True

    def _predict(self, features: pd.DataFrame) -> np.ndarray:
        return features["mean_8"].to_numpy(dtype=float)


# Features measured in units, which are divided by the product's own sales level.
UNIT_FEATURES = [
    name
    for name in FEATURES
    if name.startswith(("lag_", "mean_", "std_"))
    or name in ("lifetime_mean", "same_week_last_year", "season_mean_last_year")
]


class RelativeTreeModel(ForecastModel):
    """Boosted trees that predict demand relative to each product's usual level.

    Weekly sales range from under one unit to thousands. Dividing by the 26-week mean lets
    products of every size share one pattern ("30% above normal before Christmas") and stops
    a few bulk orders from dominating training. Weighting by the same level keeps errors
    measured in units, so large products still count for more.

    Poisson loss predicts the *mean*. Absolute-error loss would predict the median, which
    for skewed demand is far too low (see docs/DECISIONS.md).
    """

    defaults: dict[str, Any]
    estimator_class: type

    def __init__(self, **params: Any) -> None:
        super().__init__(**{**self.defaults, **params})
        self.estimator = self.estimator_class(**self.params)

    @staticmethod
    def _level(features: pd.DataFrame) -> np.ndarray:
        # The +1 avoids dividing by zero for products with no recent sales.
        return features["mean_26"].to_numpy(dtype=float) + 1

    def _relative(self, features: pd.DataFrame) -> pd.DataFrame:
        level = self._level(features)
        relative = features[FEATURES].copy()
        relative[UNIT_FEATURES] = relative[UNIT_FEATURES].div(level, axis=0)
        return relative.assign(log_level=np.log(level))

    def fit(self, features: pd.DataFrame, target: np.ndarray) -> ForecastModel:
        level = self._level(features)
        self.estimator.fit(
            self._relative(features), target / level, sample_weight=level / level.mean()
        )
        return self

    def _predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(self._relative(features)) * self._level(features)


class HistGradientBoosting(RelativeTreeModel):
    name, label = "hist_gradient_boosting", "Histogram gradient boosting (scikit-learn)"
    estimator_class = HistGradientBoostingRegressor
    defaults = {
        "loss": "poisson",
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 300,
        "l2_regularization": 1.0,
        "early_stopping": False,
        "random_state": SEED,
    }


class XGBoost(RelativeTreeModel):
    name, label = "xgboost", "XGBoost"
    estimator_class = XGBRegressor
    defaults = {
        "objective": "count:poisson",
        "learning_rate": 0.05,
        "n_estimators": 300,
        "max_depth": 6,
        "min_child_weight": 200,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "tree_method": "hist",
        "random_state": SEED,
    }


MODELS: dict[str, type[ForecastModel]] = {
    model.name: model
    for model in (Naive, SeasonalNaive, MovingAverage, HistGradientBoosting, XGBoost)
}


def create_model(name: str, params: dict[str, Any] | None = None) -> ForecastModel:
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(MODELS)}.")
    return MODELS[name](**(params or {}))
