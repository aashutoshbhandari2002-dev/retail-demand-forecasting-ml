import pandas as pd
import pytest

from ml.data.aggregation import (
    complete_week_range,
    daily_demand,
    product_summary,
    weekly_demand,
)
from ml.data.cleaning import clean_transactions
from ml.data.loading import SOURCE_SHEET, rename_to_canonical
from ml.data.profiling import exploratory_summary, quality_report
from tests.factories import history, row, transactions


def clean(*rows):
    frame = rename_to_canonical(transactions(*rows)).assign(**{SOURCE_SHEET: "csv"})
    return clean_transactions(frame)


def test_demand_returns_and_net_are_separate():
    frame = clean(
        row(quantity=10),
        row(invoice="C500002", quantity=-4, date="2010-03-03"),
        row(invoice="500003", quantity=-99),
        row(invoice="500004", quantity=50, price=0),
    )
    weekly = weekly_demand(frame).iloc[0]
    assert weekly["demand_units"] == 10
    assert weekly["returned_units"] == 4
    assert weekly["net_units"] == 6
    assert weekly["revenue"] == pytest.approx(25.0)


def test_voided_order_counts_as_neither_demand_nor_return():
    frame = clean(
        row(quantity=10),
        row(invoice="500002", quantity=80995),
        row(invoice="C500003", quantity=-80995, date="2010-03-02 10:12:00"),
    )
    weekly = weekly_demand(frame).iloc[0]
    assert weekly["demand_units"] == 10
    assert weekly["returned_units"] == 0


@pytest.mark.parametrize(
    ("first", "last", "expected"),
    [
        ("2010-03-01", "2010-03-14", ("2010-03-01", "2010-03-08")),
        ("2010-03-02", "2010-03-19", ("2010-03-08", "2010-03-08")),
        ("2010-03-02", "2010-03-05", None),
    ],
)
def test_partial_weeks_are_excluded(first, last, expected):
    result = complete_week_range(pd.Series(pd.to_datetime([first, last])))
    assert result == (None if expected is None else tuple(map(pd.Timestamp, expected)))


def test_no_dates_gives_no_weeks():
    assert complete_week_range(pd.Series([pd.NaT])) is None


def test_daily_series_includes_days_without_sales():
    daily = daily_demand(clean(row(), row(date="2010-03-05")))
    assert daily["demand_units"].tolist() == [6, 0, 0, 6]


def test_product_summary_uses_most_common_description():
    frame = clean(
        row(description="LANTERN"),
        row(invoice="2", description="LANTERN"),
        row(invoice="3", description="lantern??"),
    )
    products = product_summary(frame, weekly_demand(frame))
    assert products.loc[0, "description"] == "LANTERN"
    assert products.loc[0, "order_count"] == 3


def test_quality_report_accounts_for_every_row():
    frame = clean(row(), row(), row(code=None), row(quantity=-1), row(customer=None))
    report = quality_report(frame)
    assert sum(kind["count"] for kind in report["record_types"]) == report["row_count"] == 5
    assert report["raw_checks"]["missing_customer_id"] == 1
    assert report["duplicates"]["total"] == 1


def test_exploratory_totals_match_weekly_data():
    frame = clean(*history(weeks=10, products=2).itertuples(index=False, name=None))
    weekly = weekly_demand(frame)
    summary = exploratory_summary(frame, weekly)
    assert summary["totals"]["demand_units"] == sum(w["demand_units"] for w in summary["weekly"])


def test_summaries_survive_a_file_without_sales():
    frame = clean(row(quantity=-1))
    weekly = weekly_demand(frame)
    assert product_summary(frame, weekly).empty
    assert exploratory_summary(frame, weekly)["totals"]["demand_units"] == 0
