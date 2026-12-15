"""A dense product-by-week demand matrix and the rules for which products qualify."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd

from ml.data.aggregation import DEMAND
from ml.data.cleaning import WEEK_START
from ml.data.schema import STOCK_CODE


class Ineligible(StrEnum):
    SHORT_HISTORY = "short_history"
    TOO_FEW_SALES_WEEKS = "too_few_sales_weeks"
    INACTIVE = "inactive"


@dataclass(frozen=True)
class EligibilityRules:
    min_history_weeks: int = 26
    min_sales_weeks: int = 12
    max_inactive_weeks: int = 12

    def explain(self, reason: Ineligible) -> str:
        return {
            Ineligible.SHORT_HISTORY: (
                f"First sold less than {self.min_history_weeks} weeks before the cutoff, "
                "too recent to learn its demand pattern."
            ),
            Ineligible.TOO_FEW_SALES_WEEKS: (
                f"Sold in fewer than {self.min_sales_weeks} separate weeks, "
                "too sparse to separate signal from noise."
            ),
            Ineligible.INACTIVE: (
                f"No sales in the last {self.max_inactive_weeks} weeks. It may be discontinued, "
                "or it may have been unavailable: sales data cannot tell these apart."
            ),
        }[reason]


@dataclass(frozen=True)
class DemandPanel:
    """``values[p, w]`` is the demand for product p in week w.

    Zero means the product was on sale and nobody bought it. NaN means the week came
    before its first sale, when there was no demand to observe.
    """

    products: np.ndarray
    weeks: pd.DatetimeIndex
    values: np.ndarray

    def week_index(self, week: pd.Timestamp) -> int:
        return int(self.weeks.get_loc(week))


def build_panel(
    weekly: pd.DataFrame, first_week: pd.Timestamp, last_week: pd.Timestamp
) -> DemandPanel:
    """Pivot weekly demand, filling weeks without sales after launch with zero."""
    weeks = pd.date_range(first_week, last_week, freq="7D")
    inside = weekly[weekly[WEEK_START].between(first_week, last_week) & (weekly[DEMAND] > 0)]
    if inside.empty:
        raise ValueError("There are no sales in the complete weeks of this dataset.")
    matrix = (
        inside.pivot_table(index=STOCK_CODE, columns=WEEK_START, values=DEMAND, aggfunc="sum")
        .reindex(columns=weeks)
        .sort_index()
    )
    values = matrix.to_numpy(dtype=float)
    launched = np.cumsum(~np.isnan(values), axis=1) > 0
    values = np.where(launched & np.isnan(values), 0.0, values)
    return DemandPanel(matrix.index.to_numpy(dtype=object), weeks, values)


def ineligibility(panel: DemandPanel, origin: int, rules: EligibilityRules) -> np.ndarray:
    """Reason each product cannot be forecast from week ``origin``, or None if it can.

    Only weeks up to and including ``origin`` are read. Judging eligibility on the whole
    dataset would select products that are known to survive, which leaks the future.
    """
    known = panel.values[:, : origin + 1]
    history = (~np.isnan(known)).sum(axis=1)
    sales_weeks = (np.nan_to_num(known) > 0).sum(axis=1)
    recent = np.nan_to_num(known[:, -rules.max_inactive_weeks :]).sum(axis=1)

    reasons = np.full(len(panel.products), None, dtype=object)
    reasons[recent == 0] = Ineligible.INACTIVE
    reasons[sales_weeks < rules.min_sales_weeks] = Ineligible.TOO_FEW_SALES_WEEKS
    reasons[history < rules.min_history_weeks] = Ineligible.SHORT_HISTORY
    return reasons
