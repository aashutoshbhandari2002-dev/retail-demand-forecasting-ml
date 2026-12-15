"""Forecast error metrics that stay meaningful when actual demand is zero."""

from __future__ import annotations

import numpy as np


def evaluate(actual: np.ndarray, forecast: np.ndarray) -> dict[str, float | None]:
    """MAE, RMSE, WAPE and bias.

    WAPE is total absolute error over total actual demand. MAPE divides by each actual
    value, so a single zero-demand week would make it infinite.
    """
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    if actual.shape != forecast.shape:
        raise ValueError("Actual and forecast values must have the same shape.")
    if actual.size == 0:
        raise ValueError("Cannot evaluate an empty forecast.")
    if not (np.isfinite(actual).all() and np.isfinite(forecast).all()):
        raise ValueError("Actual and forecast values must be finite.")

    error = forecast - actual
    total = np.abs(actual).sum()
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "wape": float(np.abs(error).sum() / total) if total else None,
        "bias": float(error.sum() / total) if total else None,
    }
