"""Every database query in one place. Services never write SQL themselves."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import pandas as pd
from sqlalchemy import Select, func, insert, select, text, update
from sqlalchemy.orm import Session, selectinload

from backend.app.db.models import (
    Base,
    Dataset,
    Experiment,
    Forecast,
    HoldoutPrediction,
    IneligibleProduct,
    Product,
    Status,
    WeeklyDemand,
    now,
)

CHUNK = 5_000
PRODUCT_SORTS = {
    "revenue": Product.revenue,
    "demand_units": Product.demand_units,
    "returned_units": Product.returned_units,
    "order_count": Product.order_count,
}


class Repository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def ping(self) -> None:
        self.session.execute(text("SELECT 1"))

    def bulk_insert(self, table: type[Base], frame: pd.DataFrame, **constants: Any) -> None:
        """Insert a frame in chunks, inside the caller's transaction."""
        frame = frame.assign(**constants)
        for start in range(0, len(frame), CHUNK):
            rows = frame.iloc[start : start + CHUNK].to_dict("records")
            self.session.execute(insert(table), rows)

    def _page(self, query: Select, limit: int, offset: int) -> tuple[Sequence[Any], int]:
        counted = select(func.count()).select_from(query.order_by(None).subquery())
        total = self.session.scalar(counted) or 0
        return self.session.scalars(query.limit(limit).offset(offset)).all(), total

    def fail_interrupted(self) -> int:
        """Jobs run inside the API process, so a restart means they can never finish."""
        failed = 0
        for table in (Dataset, Experiment):
            result = self.session.execute(
                update(table)
                .where(table.status.in_([Status.QUEUED, Status.RUNNING]))
                .values(
                    status=Status.FAILED,
                    error_message="The server restarted before this finished. Please try again.",
                    finished_at=now(),
                )
            )
            failed += result.rowcount
        return failed

    # Datasets

    def dataset(self, dataset_id: str) -> Dataset | None:
        return self.session.get(Dataset, dataset_id)

    def datasets(self, limit: int, offset: int) -> tuple[Sequence[Dataset], int]:
        return self._page(select(Dataset).order_by(Dataset.created_at.desc()), limit, offset)

    def products(
        self, dataset_id: str, search: str | None, sort: str, limit: int, offset: int
    ) -> tuple[Sequence[Product], int]:
        query = select(Product).where(Product.dataset_id == dataset_id)
        if search:
            query = query.where(
                Product.stock_code.icontains(search, autoescape=True)
                | Product.description.icontains(search, autoescape=True)
            )
        query = query.order_by(PRODUCT_SORTS[sort].desc(), Product.stock_code)
        return self._page(query, limit, offset)

    def product(self, dataset_id: str, stock_code: str) -> Product | None:
        return self.session.get(Product, (dataset_id, stock_code))

    def product_history(self, dataset_id: str, stock_code: str) -> Sequence[WeeklyDemand]:
        return self.session.scalars(
            select(WeeklyDemand)
            .where(WeeklyDemand.dataset_id == dataset_id, WeeklyDemand.stock_code == stock_code)
            .order_by(WeeklyDemand.week_start)
        ).all()

    def weekly_frame(self, dataset_id: str) -> pd.DataFrame:
        rows = self.session.execute(
            select(
                WeeklyDemand.stock_code, WeeklyDemand.week_start, WeeklyDemand.demand_units
            ).where(WeeklyDemand.dataset_id == dataset_id)
        ).all()
        frame = pd.DataFrame(rows, columns=["stock_code", "week_start", "demand_units"])
        frame["week_start"] = pd.to_datetime(frame["week_start"])
        return frame

    # Experiments

    def experiment(self, experiment_id: str) -> Experiment | None:
        return self.session.scalar(
            select(Experiment)
            .where(Experiment.id == experiment_id)
            .options(selectinload(Experiment.model_runs))
        )

    def experiments(
        self, dataset_id: str | None, limit: int, offset: int
    ) -> tuple[Sequence[Experiment], int]:
        query = (
            select(Experiment)
            .options(selectinload(Experiment.model_runs))
            .order_by(Experiment.created_at.desc())
        )
        if dataset_id:
            query = query.where(Experiment.dataset_id == dataset_id)
        return self._page(query, limit, offset)

    def forecasts(
        self, experiment_id: str, stock_code: str | None, limit: int, offset: int
    ) -> tuple[Sequence[Forecast], int]:
        query = select(Forecast).where(Forecast.experiment_id == experiment_id)
        if stock_code:
            query = query.where(Forecast.stock_code == stock_code)
        return self._page(query.order_by(Forecast.stock_code, Forecast.week_start), limit, offset)

    def forecasts_for(
        self, experiment_id: str, stock_codes: Iterable[str]
    ) -> dict[str, list[Forecast]]:
        grouped: dict[str, list[Forecast]] = {}
        for forecast in self.session.scalars(
            select(Forecast)
            .where(Forecast.experiment_id == experiment_id, Forecast.stock_code.in_(stock_codes))
            .order_by(Forecast.week_start)
        ):
            grouped.setdefault(forecast.stock_code, []).append(forecast)
        return grouped

    def ineligible(
        self, experiment_id: str, limit: int, offset: int
    ) -> tuple[Sequence[IneligibleProduct], int]:
        return self._page(
            select(IneligibleProduct)
            .where(IneligibleProduct.experiment_id == experiment_id)
            .order_by(IneligibleProduct.stock_code),
            limit,
            offset,
        )

    def ineligible_product(self, experiment_id: str, stock_code: str) -> IneligibleProduct | None:
        return self.session.get(IneligibleProduct, (experiment_id, stock_code))

    def holdout_predictions(
        self, experiment_id: str, stock_code: str
    ) -> Sequence[HoldoutPrediction]:
        return self.session.scalars(
            select(HoldoutPrediction)
            .where(
                HoldoutPrediction.experiment_id == experiment_id,
                HoldoutPrediction.stock_code == stock_code,
            )
            .order_by(HoldoutPrediction.model_name, HoldoutPrediction.week_start)
        ).all()
