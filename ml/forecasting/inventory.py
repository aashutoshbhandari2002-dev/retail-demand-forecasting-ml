"""Replenishment suggestions from a forecast and stock figures supplied by the user.

Formulas (see docs/ML_METHODOLOGY.md):

    lead-time demand  = forecast demand over the supplier lead time
    safety stock      = z(service level) * weekly demand std * sqrt(lead time in weeks)
    reorder point     = lead-time demand + safety stock
    order-up-to level = forecast demand over (lead time + review period) + safety stock
    suggested order   = order-up-to level - stock position, when position <= reorder point
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist


@dataclass(frozen=True)
class StockInput:
    current_stock: float
    lead_time_days: float
    on_order: float = 0.0
    safety_stock: float | None = None
    service_level: float = 0.95
    review_period_days: float = 7.0

    def __post_init__(self) -> None:
        if min(self.current_stock, self.on_order, self.lead_time_days) < 0:
            raise ValueError("Stock, units on order and lead time cannot be negative.")
        if self.review_period_days <= 0:
            raise ValueError("The review period must be longer than zero days.")
        if self.safety_stock is not None and self.safety_stock < 0:
            raise ValueError("Safety stock cannot be negative.")
        if not 0.5 <= self.service_level < 1:
            raise ValueError("The service level must be at least 0.5 and below 1.")


@dataclass(frozen=True)
class Recommendation:
    forecast_weekly_average: float
    lead_time_demand: float
    safety_stock: float
    safety_stock_source: str
    stock_position: float
    reorder_point: float
    order_up_to_level: float
    reorder_now: bool
    suggested_order: int
    weeks_of_cover: float | None
    extrapolated: bool


def demand_over(weekly_forecast: Sequence[float], days: float) -> float:
    """Demand in the next ``days`` days, spreading each week evenly over seven days.

    Beyond the forecast horizon, the average forecast week is assumed to continue.
    """
    weeks = days / 7
    whole = min(int(weeks), len(weekly_forecast))
    total = sum(weekly_forecast[:whole])
    remaining = weeks - whole
    if whole < len(weekly_forecast):
        return total + remaining * weekly_forecast[whole]
    return total + remaining * sum(weekly_forecast) / len(weekly_forecast)


def recommend(
    weekly_forecast: Sequence[float], weekly_std: float, stock: StockInput
) -> Recommendation:
    if not weekly_forecast:
        raise ValueError("A forecast is needed to make a recommendation.")
    average = sum(weekly_forecast) / len(weekly_forecast)
    lead_time_demand = demand_over(weekly_forecast, stock.lead_time_days)
    if stock.safety_stock is not None:
        safety, source = stock.safety_stock, "provided"
    else:
        z = NormalDist().inv_cdf(stock.service_level)
        safety, source = z * weekly_std * math.sqrt(stock.lead_time_days / 7), "calculated"

    position = stock.current_stock + stock.on_order
    reorder_point = lead_time_demand + safety
    protection_days = stock.lead_time_days + stock.review_period_days
    order_up_to = demand_over(weekly_forecast, protection_days) + safety
    reorder_now = position <= reorder_point
    return Recommendation(
        forecast_weekly_average=average,
        lead_time_demand=lead_time_demand,
        safety_stock=safety,
        safety_stock_source=source,
        stock_position=position,
        reorder_point=reorder_point,
        order_up_to_level=order_up_to,
        reorder_now=reorder_now,
        suggested_order=max(0, math.ceil(order_up_to - position)) if reorder_now else 0,
        weeks_of_cover=position / average if average > 0 else None,
        extrapolated=protection_days > 7 * len(weekly_forecast),
    )
