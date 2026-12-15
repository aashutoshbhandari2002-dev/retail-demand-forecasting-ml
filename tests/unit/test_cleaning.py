import pandas as pd
import pytest

from ml.data.cleaning import clean_transactions
from ml.data.loading import rename_to_canonical
from tests.factories import row, transactions


def clean(*rows):
    return clean_transactions(rename_to_canonical(transactions(*rows)))


def labels(*rows):
    return clean(*rows)["record_type"].tolist()


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, "sale"),
        ({"invoice": "C500001", "quantity": -6}, "cancellation"),
        ({"quantity": -6}, "negative_adjustment"),
        ({"quantity": 0}, "invalid_quantity"),
        ({"quantity": "six"}, "invalid_quantity"),
        ({"date": "not a date"}, "invalid_date"),
        ({"date": None}, "invalid_date"),
        ({"code": None}, "missing_stock_code"),
        ({"code": "  "}, "missing_stock_code"),
        ({"price": 0}, "invalid_price"),
        ({"price": -1}, "invalid_price"),
        ({"price": None}, "invalid_price"),
        ({"code": "POST"}, "non_product"),
        ({"code": "m"}, "non_product"),
        ({"code": "gift_0001_20"}, "non_product"),
        ({"code": "TEST001"}, "non_product"),
        ({"customer": None, "description": None}, "sale"),
    ],
)
def test_each_row_gets_the_expected_label(overrides, expected):
    assert labels(row(**overrides)) == [expected]


def test_no_rows_are_removed():
    frame = clean(row(), row(), row(code=None), row(quantity=-1), row(date="bad"))
    assert len(frame) == 5
    assert frame["record_type"].notna().all()


def test_first_duplicate_is_kept():
    assert labels(row(), row(), row()) == ["sale", "duplicate", "duplicate"]


def test_product_codes_are_normalised():
    frame = clean(row(code="15056bl"), row(code=" 15056BL "), row(code=22423.0))
    assert frame["stock_code"].tolist() == ["15056BL", "15056BL", "22423"]


def test_iso_and_uk_dates_in_one_column():
    frame = clean(row(date="2010-03-02 10:00:00"), row(date="05/03/2010 10:00"))
    assert frame["invoice_date"].dt.date.astype(str).tolist() == ["2010-03-02", "2010-03-05"]


def test_weeks_start_on_monday():
    frame = clean(row(date="2010-03-07 23:59:00"), row(date="2010-03-08 00:00:00"))
    assert frame["week_start"].tolist() == [
        pd.Timestamp("2010-03-01"),
        pd.Timestamp("2010-03-08"),
    ]


def cancel(**overrides):
    values = {"invoice": "C500002", "quantity": -6, "date": "2010-03-02 10:15:00"}
    return row(**(values | overrides))


def test_same_week_full_cancellation_voids_the_sale():
    assert labels(row(), cancel()) == ["voided_sale", "cancellation"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"date": "2010-03-09 10:00:00"},  # Later week: using it would leak the future.
        {"date": "2010-03-01 10:00:00"},  # Cancelled before the sale.
        {"quantity": -5},
        {"customer": "99999"},
        {"customer": None},
    ],
)
def test_unrelated_cancellations_do_not_void_a_sale(overrides):
    assert labels(row(), cancel(**overrides))[0] == "sale"


def test_one_cancellation_voids_only_one_sale():
    result = labels(row(), row(invoice="500009", date="2010-03-02 10:05:00"), cancel())
    assert sorted(result) == ["cancellation", "sale", "voided_sale"]
