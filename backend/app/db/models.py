"""Database tables."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import JSON, Date, DateTime, ForeignKey, ForeignKeyConstraint, Index, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

JsonType = JSON().with_variant(JSONB(), "postgresql")


class Status(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    READY = "ready"
    FAILED = "failed"


def new_id() -> str:
    return str(uuid.uuid4())


def now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    type_annotation_map = {
        datetime: DateTime(timezone=True),
        dict[str, Any]: JsonType,
        list[dict[str, Any]]: JsonType,
    }


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(200))
    original_filename: Mapped[str] = mapped_column(String(255))
    stored_filename: Mapped[str] = mapped_column(String(255))
    size_bytes: Mapped[int]
    sha256: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), default=Status.QUEUED)
    error_message: Mapped[str | None] = mapped_column(Text)
    row_count: Mapped[int | None]
    first_week: Mapped[date | None] = mapped_column(Date)
    last_week: Mapped[date | None] = mapped_column(Date)
    quality: Mapped[dict[str, Any] | None]
    exploration: Mapped[dict[str, Any] | None]
    created_at: Mapped[datetime] = mapped_column(default=now, index=True)
    finished_at: Mapped[datetime | None]


class Product(Base):
    __tablename__ = "products"
    __table_args__ = (Index("ix_products_dataset_revenue", "dataset_id", "revenue"),)

    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), primary_key=True
    )
    stock_code: Mapped[str] = mapped_column(String(100), primary_key=True)
    description: Mapped[str | None] = mapped_column(Text)
    demand_units: Mapped[float]
    returned_units: Mapped[float]
    revenue: Mapped[float]
    order_count: Mapped[int]
    active_weeks: Mapped[int]
    first_week: Mapped[date] = mapped_column(Date)
    last_week: Mapped[date] = mapped_column(Date)


class WeeklyDemand(Base):
    """Weeks with activity only. A missing week means nothing was sold or returned."""

    __tablename__ = "weekly_demand"

    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), primary_key=True
    )
    stock_code: Mapped[str] = mapped_column(String(100), primary_key=True)
    week_start: Mapped[date] = mapped_column(Date, primary_key=True)
    demand_units: Mapped[float]
    returned_units: Mapped[float]
    net_units: Mapped[float]
    revenue: Mapped[float]


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(20), default=Status.QUEUED)
    progress: Mapped[str | None] = mapped_column(Text)
    error_message: Mapped[str | None] = mapped_column(Text)
    horizon: Mapped[int]
    validation_folds: Mapped[int]
    best_model: Mapped[str | None] = mapped_column(String(50))
    periods: Mapped[dict[str, Any] | None]
    summary: Mapped[dict[str, Any] | None]
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64))
    artifact_uri: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=now, index=True)
    finished_at: Mapped[datetime | None]

    model_runs: Mapped[list[ModelRun]] = relationship(
        order_by="ModelRun.validation_rmse", cascade="all, delete-orphan"
    )


class ModelRun(Base):
    __tablename__ = "model_runs"

    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), primary_key=True
    )
    model_name: Mapped[str] = mapped_column(String(50), primary_key=True)
    label: Mapped[str] = mapped_column(String(100))
    is_baseline: Mapped[bool]
    params: Mapped[dict[str, Any]]
    folds: Mapped[list[dict[str, Any]]]
    validation_mae: Mapped[float]
    validation_rmse: Mapped[float]
    validation_wape: Mapped[float | None]
    validation_bias: Mapped[float | None]
    test_mae: Mapped[float]
    test_rmse: Mapped[float]
    test_wape: Mapped[float | None]
    test_bias: Mapped[float | None]
    fit_seconds: Mapped[float]
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64))


class Forecast(Base):
    __tablename__ = "forecasts"

    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), primary_key=True
    )
    stock_code: Mapped[str] = mapped_column(String(100), primary_key=True)
    week_start: Mapped[date] = mapped_column(Date, primary_key=True)
    horizon: Mapped[int]
    forecast_units: Mapped[float]
    recent_weekly_std: Mapped[float]


class HoldoutPrediction(Base):
    """What each model predicted for the final test weeks, next to what happened."""

    __tablename__ = "holdout_predictions"
    __table_args__ = (
        ForeignKeyConstraint(
            ["experiment_id", "model_name"],
            ["model_runs.experiment_id", "model_runs.model_name"],
            ondelete="CASCADE",
        ),
    )

    experiment_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    stock_code: Mapped[str] = mapped_column(String(100), primary_key=True)
    week_start: Mapped[date] = mapped_column(Date, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(50), primary_key=True)
    actual: Mapped[float]
    predicted: Mapped[float]


class IneligibleProduct(Base):
    __tablename__ = "ineligible_products"

    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), primary_key=True
    )
    stock_code: Mapped[str] = mapped_column(String(100), primary_key=True)
    reason: Mapped[str] = mapped_column(String(50))
    explanation: Mapped[str] = mapped_column(Text)
