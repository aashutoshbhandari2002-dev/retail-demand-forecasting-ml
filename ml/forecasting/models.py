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


class HistGradientBoosting(ForecastModel):
    """Scikit-learn boosted trees. Poisson loss suits non-negative, skewed counts."""

    name, label = "hist_gradient_boosting", "Histogram gradient boosting (scikit-learn)"
    defaults = {
        "loss": "poisson",
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 100,
        "l2_regularization": 1.0,
        "early_stopping": False,
        "random_state": SEED,
    }

    def __init__(self, **params: Any) -> None:
        super().__init__(**{**self.defaults, **params})
        self.estimator = HistGradientBoostingRegressor(**self.params)

    def fit(self, features: pd.DataFrame, target: np.ndarray) -> ForecastModel:
        self.estimator.fit(features[FEATURES], target)
        return self

    def _predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(features[FEATURES])


class XGBoost(ForecastModel):
    """XGBoost with the same loss, for a like-for-like comparison."""

    name, label = "xgboost", "XGBoost"
    defaults = {
        "objective": "count:poisson",
        "learning_rate": 0.05,
        "n_estimators": 300,
        "max_depth": 6,
        "min_child_weight": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "tree_method": "hist",
        "random_state": SEED,
    }

    def __init__(self, **params: Any) -> None:
        super().__init__(**{**self.defaults, **params})
        self.estimator = XGBRegressor(**self.params)

    def fit(self, features: pd.DataFrame, target: np.ndarray) -> ForecastModel:
        self.estimator.fit(features[FEATURES], target)
        return self

    def _predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(features[FEATURES])


MODELS: dict[str, type[ForecastModel]] = {
    model.name: model
    for model in (Naive, SeasonalNaive, MovingAverage, HistGradientBoosting, XGBoost)
}


def create_model(name: str, params: dict[str, Any] | None = None) -> ForecastModel:
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(MODELS)}.")
    return MODELS[name](**(params or {}))
