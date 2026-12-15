"""Turn labelled transactions into weekly product demand."""

from __future__ import annotations

import pandas as pd

from ml.data.cleaning import RECORD_TYPE, WEEK_START, week_start
from ml.data.schema import (
    COUNTRY,
    DESCRIPTION,
    INVOICE,
    INVOICE_DATE,
    QUANTITY,
    STOCK_CODE,
    UNIT_PRICE,
    RecordType,
)

DEMAND = "demand_units"
RETURNED = "returned_units"
NET = "net_units"
REVENUE = "revenue"


def complete_week_range(dates: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """First and last Monday-to-Sunday weeks fully covered by the data.

    A part-recorded week looks like a collapse in demand, so it is not used for modelling.
    """
    dates = dates.dropna()
    if dates.empty:
        return None
    first_day, last_day = dates.min().normalize(), dates.max().normalize()
    first = first_day + pd.Timedelta(days=(7 - first_day.dayofweek) % 7)
    last = last_day - pd.Timedelta(days=last_day.dayofweek)
    if last_day.dayofweek != 6:
        last -= pd.Timedelta(days=7)
    return (first, last) if first <= last else None


def _split_units(clean: pd.DataFrame) -> pd.DataFrame:
    """Demand, returns and revenue per row, for product rows only."""
    relevant = clean[clean[RECORD_TYPE].isin([RecordType.SALE, RecordType.CANCELLATION])].copy()
    is_sale = relevant[RECORD_TYPE] == RecordType.SALE
    relevant[DEMAND] = relevant[QUANTITY].where(is_sale, 0.0)
    relevant[RETURNED] = (-relevant[QUANTITY]).where(~is_sale, 0.0).clip(lower=0)
    relevant[REVENUE] = (relevant[QUANTITY] * relevant[UNIT_PRICE]).where(is_sale, 0.0)
    return relevant


def _exclude_voiding_cancellations(clean: pd.DataFrame) -> pd.DataFrame:
    """Voided sales are not demand, so the cancellations that voided them are not returns."""
    voided = clean[clean[RECORD_TYPE] == RecordType.VOIDED_SALE]
    if voided.empty:
        return clean
    keys = ["customer_id", STOCK_CODE, WEEK_START, "_units"]
    counts = voided.assign(_units=voided[QUANTITY].abs()).groupby(keys).size().rename("_voids")
    cancels = clean[clean[RECORD_TYPE] == RecordType.CANCELLATION].copy()
    cancels["_units"] = cancels[QUANTITY].abs()
    cancels["_nth"] = cancels.sort_values(INVOICE_DATE).groupby(keys).cumcount()
    matched = cancels.join(counts, on=keys)
    return clean.drop(index=matched.index[matched["_nth"] < matched["_voids"].fillna(0)])


def weekly_demand(clean: pd.DataFrame) -> pd.DataFrame:
    """One row per product and week with activity. Weeks without activity are absent."""
    units = _split_units(_exclude_voiding_cancellations(clean))
    weekly = (
        units.groupby([STOCK_CODE, WEEK_START], observed=True)[[DEMAND, RETURNED, REVENUE]]
        .sum()
        .reset_index()
    )
    weekly[NET] = weekly[DEMAND] - weekly[RETURNED]
    return weekly


def daily_demand(clean: pd.DataFrame) -> pd.DataFrame:
    """Total demand and revenue per calendar day, including days without sales."""
    sales = clean[clean[RECORD_TYPE] == RecordType.SALE]
    if sales.empty:
        return pd.DataFrame(columns=["date", DEMAND, REVENUE])
    daily = (
        sales.assign(date=sales[INVOICE_DATE].dt.normalize(), **{DEMAND: sales[QUANTITY]})
        .assign(**{REVENUE: sales[QUANTITY] * sales[UNIT_PRICE]})
        .groupby("date")[[DEMAND, REVENUE]]
        .sum()
    )
    days = pd.date_range(daily.index.min(), daily.index.max(), freq="D", name="date")
    return daily.reindex(days, fill_value=0.0).reset_index()


def product_summary(clean: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    """Lifetime totals per product, with its most frequently used description."""
    sales = clean[clean[RECORD_TYPE] == RecordType.SALE]
    names = (
        sales.dropna(subset=[DESCRIPTION])
        .groupby([STOCK_CODE, DESCRIPTION], observed=True)
        .size()
        .rename("uses")
        .reset_index()
        .sort_values(["uses", DESCRIPTION], ascending=[False, True])
        .drop_duplicates(STOCK_CODE)
        .set_index(STOCK_CODE)[DESCRIPTION]
    )
    totals = weekly.groupby(STOCK_CODE)[[DEMAND, RETURNED, REVENUE]].sum()
    selling = weekly[weekly[DEMAND] > 0].groupby(STOCK_CODE)[WEEK_START]
    totals = totals.join(names).join(
        selling.agg(first_week="min", last_week="max", active_weeks="count")
    )
    totals["order_count"] = sales.groupby(STOCK_CODE)[INVOICE].nunique()
    totals = totals.dropna(subset=["first_week"])
    totals["order_count"] = totals["order_count"].fillna(0).astype(int)
    totals["active_weeks"] = totals["active_weeks"].astype(int)
    return totals.reset_index()


def country_summary(clean: pd.DataFrame) -> pd.DataFrame:
    sales = clean[clean[RECORD_TYPE] == RecordType.SALE]
    sales = sales.assign(**{REVENUE: sales[QUANTITY] * sales[UNIT_PRICE]})
    return (
        sales.assign(**{COUNTRY: sales[COUNTRY].fillna("Unknown")})
        .groupby(COUNTRY)
        .agg(demand_units=(QUANTITY, "sum"), revenue=(REVENUE, "sum"), orders=(INVOICE, "nunique"))
        .sort_values("revenue", ascending=False)
        .reset_index()
    )


__all__ = [
    "complete_week_range",
    "country_summary",
    "daily_demand",
    "product_summary",
    "week_start",
    "weekly_demand",
]
