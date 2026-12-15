"""Leakage-safe features for direct multi-step forecasting.

One row means: "standing at the end of week ``origin``, predict demand ``horizon`` weeks
ahead". Every feature is computed from ``values[:, :origin + 1]`` or from the calendar of
the target week, which is known in advance. Nothing after the origin is ever read.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable

import numpy as np
import pandas as pd

from ml.forecasting.panel import DemandPanel

# lag_1 is the last completed week at the origin, lag_2 the week before that, and so on.
LAGS = (1, 2, 3, 4, 8, 12)
WINDOWS = (4, 8, 12, 26)
SEASON = 52

FEATURES = [
    *(f"lag_{lag}" for lag in LAGS),
    *(f"mean_{window}" for window in WINDOWS),
    *(f"std_{window}" for window in WINDOWS),
    "zero_share_12",
    "trend_4_over_12",
    "lifetime_mean",
    "weeks_since_launch",
    "weeks_since_sale",
    "same_week_last_year",
    "season_mean_last_year",
    "horizon",
    "target_week_of_year",
    "target_month",
    "target_weeks_to_christmas",
]


def _weeks_to_christmas(week: pd.Timestamp) -> int:
    christmas = pd.Timestamp(year=week.year, month=12, day=25)
    if week > christmas:
        christmas = pd.Timestamp(year=week.year + 1, month=12, day=25)
    return (christmas - week).days // 7


def _history_features(known: np.ndarray) -> dict[str, np.ndarray]:
    """Features that depend only on demand up to the origin (the last column)."""
    products, width = known.shape
    missing = np.full(products, np.nan)
    features = {f"lag_{lag}": known[:, -lag] if lag <= width else missing for lag in LAGS}
    with warnings.catch_warnings():
        # A window that lies entirely before launch is correctly NaN.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for window in WINDOWS:
            recent = known[:, -window:]
            features[f"mean_{window}"] = np.nanmean(recent, axis=1)
            features[f"std_{window}"] = np.nanstd(recent, axis=1)
        features["lifetime_mean"] = np.nanmean(known, axis=1)
    observed = ~np.isnan(known)
    last_12 = known[:, -12:]
    features["zero_share_12"] = (last_12 == 0).sum(axis=1) / np.maximum(
        (~np.isnan(last_12)).sum(axis=1), 1
    )
    # The +1 keeps the ratio finite for products with no recent demand.
    features["trend_4_over_12"] = (features["mean_4"] + 1) / (features["mean_12"] + 1)
    features["weeks_since_launch"] = observed.sum(axis=1).astype(float)
    sold = np.nan_to_num(known) > 0
    features["weeks_since_sale"] = np.where(
        sold.any(axis=1), np.argmax(sold[:, ::-1], axis=1), np.nan
    ).astype(float)
    return features


def seasonal_value(values: np.ndarray, origin: int, horizon: int) -> np.ndarray:
    """Demand 52 weeks before the target week, NaN when that predates the data."""
    index = origin + horizon - SEASON
    if index > origin:
        raise ValueError("The horizon cannot be longer than one season.")
    return values[:, index] if index >= 0 else np.full(len(values), np.nan)


def features_at(panel: DemandPanel, origin: int, horizons: Iterable[int]) -> pd.DataFrame:
    """Feature rows for every product at one origin, one block per horizon."""
    known = panel.values[:, : origin + 1]
    history = _history_features(known)
    blocks = []
    for horizon in horizons:
        target_week = panel.weeks[origin] + pd.Timedelta(days=7 * horizon)
        block = dict(history)
        block["same_week_last_year"] = seasonal_value(known, origin, horizon)
        centre = origin + horizon - SEASON
        # Clipped at the origin, so the window never reaches past known data.
        nearby = known[:, max(centre - 1, 0) : max(centre + 2, 0)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            block["season_mean_last_year"] = (
                np.nanmean(nearby, axis=1) if nearby.shape[1] else np.full(len(known), np.nan)
            )
        block["horizon"] = float(horizon)
        block["target_week_of_year"] = float(target_week.isocalendar().week)
        block["target_month"] = float(target_week.month)
        block["target_weeks_to_christmas"] = float(_weeks_to_christmas(target_week))
        frame = pd.DataFrame(block, columns=FEATURES)
        frame.insert(0, "product", np.arange(len(panel.products)))
        frame.insert(1, "origin", origin)
        blocks.append(frame)
    return pd.concat(blocks, ignore_index=True)


def training_table(
    panel: DemandPanel, cutoff: int, horizon: int, min_history: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """All (product, origin, horizon) examples whose *target* is no later than ``cutoff``."""
    blocks, targets = [], []
    for origin in range(min_history - 1, cutoff):
        horizons = range(1, min(horizon, cutoff - origin) + 1)
        block = features_at(panel, origin, horizons)
        block = block[block["weeks_since_launch"] >= min_history]
        target_index = (block["origin"] + block["horizon"]).to_numpy(dtype=int)
        blocks.append(block)
        targets.append(panel.values[block["product"].to_numpy(), target_index])
    if not blocks or not sum(map(len, blocks)):
        raise ValueError("There is not enough history to build any training examples.")
    return pd.concat(blocks, ignore_index=True), np.concatenate(targets)
