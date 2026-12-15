"""Data quality report and exploratory summaries, as JSON-ready dictionaries."""

from __future__ import annotations

import pandas as pd

from ml.data.aggregation import (
    DEMAND,
    RETURNED,
    REVENUE,
    complete_week_range,
    country_summary,
    daily_demand,
)
from ml.data.cleaning import RECORD_TYPE, WEEK_START
from ml.data.loading import SOURCE_SHEET
from ml.data.schema import (
    CANONICAL_COLUMNS,
    COUNTRY,
    CUSTOMER_ID,
    DESCRIPTION,
    INVOICE,
    INVOICE_DATE,
    QUANTITY,
    STOCK_CODE,
    TREATMENTS,
    UNIT_PRICE,
    RecordType,
)


def _share(count: int, total: int) -> float:
    return round(100 * count / total, 3) if total else 0.0


def _iso(value: pd.Timestamp | None) -> str | None:
    return None if value is None or pd.isna(value) else value.isoformat()


def quality_report(clean: pd.DataFrame) -> dict:
    """What is in the file, what is wrong with it and how each row was treated."""
    total = len(clean)
    types = clean[RECORD_TYPE].value_counts()
    dates = clean[INVOICE_DATE]
    weeks = complete_week_range(dates)
    within_sheet = int(clean.duplicated(subset=[*CANONICAL_COLUMNS, SOURCE_SHEET]).sum())
    duplicates = int(types.get(RecordType.DUPLICATE, 0))

    return {
        "row_count": total,
        "missing_values": [
            {
                "column": column,
                "count": int(clean[column].isna().sum()),
                "percent": _share(int(clean[column].isna().sum()), total),
            }
            for column in CANONICAL_COLUMNS
        ],
        "record_types": [
            {
                "record_type": kind.value,
                "count": int(types.get(kind.value, 0)),
                "percent": _share(int(types.get(kind.value, 0)), total),
                "units": float(clean.loc[clean[RECORD_TYPE] == kind.value, QUANTITY].sum()),
                "treatment": TREATMENTS[kind],
            }
            for kind in RecordType
        ],
        "duplicates": {
            "total": duplicates,
            "within_one_sheet": within_sheet,
            "between_sheets": duplicates - within_sheet,
        },
        # Counted over every row, so these can exceed the one-label-per-row counts above.
        "raw_checks": {
            "cancellation_invoices": int(clean[INVOICE].str.startswith("C").sum()),
            "negative_quantity": int((clean[QUANTITY] < 0).sum()),
            "zero_quantity": int((clean[QUANTITY] == 0).sum()),
            "zero_price": int((clean[UNIT_PRICE] == 0).sum()),
            "negative_price": int((clean[UNIT_PRICE] < 0).sum()),
            "missing_customer_id": int(clean[CUSTOMER_ID].isna().sum()),
            "missing_description": int(clean[DESCRIPTION].isna().sum()),
        },
        "date_range": {"first": _iso(dates.min()), "last": _iso(dates.max())},
        "complete_weeks": {
            "first": _iso(weeks[0]) if weeks else None,
            "last": _iso(weeks[1]) if weeks else None,
            "count": (weeks[1] - weeks[0]).days // 7 + 1 if weeks else 0,
        },
        "unique": {
            "products": int(clean[STOCK_CODE].nunique()),
            "customers": int(clean[CUSTOMER_ID].nunique()),
            "countries": int(clean[COUNTRY].nunique()),
            "invoices": int(clean[INVOICE].nunique()),
        },
    }


def exploratory_summary(clean: pd.DataFrame, weekly: pd.DataFrame) -> dict:
    """Aggregates behind the exploratory charts."""
    by_week = weekly.groupby(WEEK_START)[[DEMAND, RETURNED, REVENUE]].sum()
    if not by_week.empty:
        every_week = pd.date_range(by_week.index.min(), by_week.index.max(), freq="7D")
        by_week = by_week.reindex(every_week, fill_value=0.0)
    daily = daily_demand(clean)
    weekday = daily.groupby(daily["date"].dt.dayofweek)[DEMAND].mean() if len(daily) else {}
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    return {
        "totals": {
            "demand_units": float(weekly[DEMAND].sum()),
            "returned_units": float(weekly[RETURNED].sum()),
            "revenue": round(float(weekly[REVENUE].sum()), 2),
            "products_sold": int(weekly.loc[weekly[DEMAND] > 0, STOCK_CODE].nunique()),
        },
        "weekly": [
            {
                "week_start": week.date().isoformat(),
                "demand_units": float(row[DEMAND]),
                "returned_units": float(row[RETURNED]),
                "revenue": round(float(row[REVENUE]), 2),
            }
            for week, row in by_week.iterrows()
        ],
        "daily": [
            {"date": day.date().isoformat(), "demand_units": float(units)}
            for day, units in zip(daily["date"], daily[DEMAND], strict=True)
        ],
        "weekday_average": [
            {"weekday": names[int(day)], "demand_units": round(float(value), 1)}
            for day, value in dict(weekday).items()
        ],
        "countries": country_summary(clean).round(2).to_dict("records"),
    }
