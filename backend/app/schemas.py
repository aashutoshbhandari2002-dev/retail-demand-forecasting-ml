"""Request and response shapes. These also generate the API documentation."""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from ml.forecasting.models import MODELS

StockCode = Annotated[
    str, StringConstraints(strip_whitespace=True, to_upper=True, min_length=1, max_length=100)
]


class ApiModel(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())


class Page[T](BaseModel):
    items: list[T]
    total: int
    limit: int
    offset: int


class Health(BaseModel):
    status: str


class DatasetOut(ApiModel):
    id: str
    name: str
    original_filename: str
    size_bytes: int
    sha256: str
    status: str
    error_message: str | None
    row_count: int | None
    first_week: date | None
    last_week: date | None
    created_at: datetime
    finished_at: datetime | None


class DatasetProfile(BaseModel):
    dataset_id: str
    quality: dict[str, Any]
    exploration: dict[str, Any]


class ProductOut(ApiModel):
    stock_code: str
    description: str | None
    demand_units: float
    returned_units: float
    revenue: float
    order_count: int
    active_weeks: int
    first_week: date
    last_week: date


class WeekOut(ApiModel):
    week_start: date
    demand_units: float
    returned_units: float
    net_units: float
    revenue: float


class ProductHistory(BaseModel):
    product: ProductOut
    weeks: list[WeekOut]


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    name: Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)] = ""
    horizon: int = Field(4, ge=1, le=12, description="Weeks to forecast.")
    validation_folds: int = Field(3, ge=1, le=6, description="Rolling-origin folds.")
    models: list[str] = Field(default_factory=lambda: list(MODELS), min_length=1)

    @model_validator(mode="after")
    def check_models(self) -> TrainRequest:
        unknown = [name for name in self.models if name not in MODELS]
        if unknown:
            raise ValueError(
                f"Unknown models: {', '.join(unknown)}. Available: {', '.join(MODELS)}"
            )
        # Results are always compared with the naive forecast, so it is always trained.
        self.models = list(dict.fromkeys(["naive", *self.models]))
        return self


class ModelRunOut(ApiModel):
    model_name: str
    label: str
    is_baseline: bool
    params: dict[str, Any]
    folds: list[dict[str, Any]]
    validation_mae: float
    validation_rmse: float
    validation_wape: float | None
    validation_bias: float | None
    test_mae: float
    test_rmse: float
    test_wape: float | None
    test_bias: float | None
    fit_seconds: float
    mlflow_run_id: str | None


class ExperimentOut(ApiModel):
    id: str
    dataset_id: str
    name: str
    status: str
    progress: str | None
    error_message: str | None
    horizon: int
    validation_folds: int
    best_model: str | None
    periods: dict[str, Any] | None
    summary: dict[str, Any] | None
    mlflow_run_id: str | None
    artifact_uri: str | None
    created_at: datetime
    finished_at: datetime | None
    model_runs: list[ModelRunOut]


class ForecastOut(ApiModel):
    stock_code: str
    week_start: date
    horizon: int
    forecast_units: float


class IneligibleOut(ApiModel):
    stock_code: str
    reason: str
    explanation: str


class HoldoutPredictionOut(ApiModel):
    model_name: str
    week_start: date
    actual: float
    predicted: float


class InventoryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stock_code: StockCode
    current_stock: float = Field(ge=0, allow_inf_nan=False)
    lead_time_days: float = Field(ge=0, le=365)
    on_order: float = Field(0, ge=0, allow_inf_nan=False)
    safety_stock: float | None = Field(
        None, ge=0, allow_inf_nan=False, description="Leave empty to calculate it."
    )


class InventoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    items: list[InventoryItem] = Field(min_length=1, max_length=5000)
    service_level: float = Field(0.95, ge=0.5, lt=1)
    review_period_days: float = Field(7, gt=0, le=90)

    @model_validator(mode="after")
    def check_unique(self) -> InventoryRequest:
        uses = Counter(item.stock_code for item in self.items)
        repeated = sorted(code for code, count in uses.items() if count > 1)
        if repeated:
            raise ValueError(f"Each product can appear once. Repeated: {', '.join(repeated[:10])}")
        return self


class InventoryRecommendation(BaseModel):
    stock_code: str
    status: Literal["ok", "no_forecast"]
    message: str | None = None
    forecast_weekly_average: float | None = None
    lead_time_demand: float | None = None
    safety_stock: float | None = None
    safety_stock_source: str | None = None
    stock_position: float | None = None
    reorder_point: float | None = None
    order_up_to_level: float | None = None
    reorder_now: bool | None = None
    suggested_order: int | None = None
    weeks_of_cover: float | None = None
    extrapolated: bool | None = None


class InventoryResponse(BaseModel):
    experiment_id: str
    recommendations: list[InventoryRecommendation]
