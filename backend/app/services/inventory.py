"""Combine stored forecasts with stock figures supplied by the user."""

from __future__ import annotations

from dataclasses import asdict

from backend.app.db.repository import Repository
from backend.app.schemas import InventoryItem, InventoryRecommendation, InventoryRequest
from backend.app.services.experiments import get_finished_experiment
from ml.forecasting.inventory import StockInput, recommend


def _no_forecast(
    repository: Repository, experiment_id: str, item: InventoryItem
) -> InventoryRecommendation:
    excluded = repository.ineligible_product(experiment_id, item.stock_code)
    return InventoryRecommendation(
        stock_code=item.stock_code,
        status="no_forecast",
        message=excluded.explanation
        if excluded
        else "This product code does not appear in the training data.",
    )


def recommend_orders(
    repository: Repository, request: InventoryRequest
) -> list[InventoryRecommendation]:
    experiment = get_finished_experiment(repository, request.experiment_id)
    forecasts = repository.forecasts_for(experiment.id, [item.stock_code for item in request.items])
    results = []
    for item in request.items:
        weeks = forecasts.get(item.stock_code)
        if not weeks:
            results.append(_no_forecast(repository, experiment.id, item))
            continue
        stock = StockInput(
            current_stock=item.current_stock,
            lead_time_days=item.lead_time_days,
            on_order=item.on_order,
            safety_stock=item.safety_stock,
            service_level=request.service_level,
            review_period_days=request.review_period_days,
        )
        recommendation = recommend(
            [week.forecast_units for week in weeks], weeks[0].recent_weekly_std, stock
        )
        results.append(
            InventoryRecommendation(
                stock_code=item.stock_code, status="ok", **asdict(recommendation)
            )
        )
    return results
