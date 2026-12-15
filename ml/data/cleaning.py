"""Convert types and give every source row exactly one label.

No row is ever dropped here. Downstream code filters on ``record_type``, so any total in
the application can be traced back to the uploaded file.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.data.schema import (
    CANONICAL_COLUMNS,
    COUNTRY,
    CUSTOMER_ID,
    DESCRIPTION,
    INVOICE,
    INVOICE_DATE,
    QUANTITY,
    STOCK_CODE,
    UNIT_PRICE,
    RecordType,
    is_non_product,
)

RECORD_TYPE = "record_type"
WEEK_START = "week_start"


def week_start(dates: pd.Series) -> pd.Series:
    """Monday 00:00 of the week containing each date."""
    return dates.dt.normalize() - pd.to_timedelta(dates.dt.dayofweek, unit="D")


def _clean_text(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip()
    return text.mask(text == "")


def _clean_identifier(values: pd.Series) -> pd.Series:
    """Excel turns whole-number identifiers into floats, so 13085.0 becomes '13085'."""
    return _clean_text(values).str.replace(r"\.0$", "", regex=True)


def _parse_dates(values: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    # ISO is tried first. Remaining values are read day-first, the UK convention.
    parsed = pd.to_datetime(values, errors="coerce", format="ISO8601")
    remaining = parsed.isna() & values.notna()
    if remaining.any():
        parsed = parsed.where(
            ~remaining,
            pd.to_datetime(values.where(remaining), errors="coerce", dayfirst=True, format="mixed"),
        )
    return parsed


def convert_types(raw: pd.DataFrame) -> pd.DataFrame:
    """Return typed columns. Values that cannot be converted become missing, not errors."""
    frame = raw.copy()
    frame[INVOICE] = _clean_identifier(frame[INVOICE]).str.upper()
    # The source mixes cases ("15056BL" and "15056bl") for the same product.
    frame[STOCK_CODE] = _clean_identifier(frame[STOCK_CODE]).str.upper()
    frame[CUSTOMER_ID] = _clean_identifier(frame[CUSTOMER_ID])
    frame[DESCRIPTION] = _clean_text(frame[DESCRIPTION])
    frame[COUNTRY] = _clean_text(frame[COUNTRY])
    frame[QUANTITY] = pd.to_numeric(frame[QUANTITY], errors="coerce").astype("float64")
    frame[UNIT_PRICE] = pd.to_numeric(frame[UNIT_PRICE], errors="coerce").astype("float64")
    frame[INVOICE_DATE] = _parse_dates(frame[INVOICE_DATE])
    return frame


def find_voided_sales(frame: pd.DataFrame, sales: pd.Series, cancels: pd.Series) -> pd.Series:
    """Mark sales fully reversed by the same customer in the same calendar week.

    The same-week limit prevents leakage. Weekly demand is only known once the week has
    ended, and by then a same-week cancellation is known too. Matching a cancellation from
    a later week would change past demand using information from the future.
    """
    keys = [CUSTOMER_ID, STOCK_CODE, "_units", WEEK_START]
    candidates = frame.loc[
        (sales | cancels) & frame[CUSTOMER_ID].notna(),
        [CUSTOMER_ID, STOCK_CODE, QUANTITY, INVOICE_DATE, WEEK_START],
    ].copy()
    candidates["_units"] = candidates[QUANTITY].abs()
    candidates["_row"] = candidates.index
    candidates = candidates.sort_values([INVOICE_DATE, "_row"])
    is_sale = candidates[QUANTITY] > 0

    # Pair the nth matching sale with the nth matching cancellation.
    sold, cancelled = candidates[is_sale].copy(), candidates[~is_sale].copy()
    for part in (sold, cancelled):
        part["_nth"] = part.groupby(keys).cumcount()
    pairs = sold.merge(cancelled, on=[*keys, "_nth"], suffixes=("", "_cancel"))
    pairs = pairs[pairs[f"{INVOICE_DATE}_cancel"] >= pairs[INVOICE_DATE]]
    return pd.Series(frame.index.isin(pairs["_row"]), index=frame.index)


def classify_records(frame: pd.DataFrame, duplicated: pd.Series) -> pd.Series:
    """Label rows. Conditions are checked in order and the first match wins."""
    quantity = frame[QUANTITY]
    non_product = frame[STOCK_CODE].map(
        {code: is_non_product(code) for code in frame[STOCK_CODE].dropna().unique()}
    )
    non_product = non_product.eq(True).fillna(False).astype(bool)
    cancelled = frame[INVOICE].str.startswith("C").fillna(False).astype(bool)

    conditions = [
        (RecordType.DUPLICATE, duplicated),
        (RecordType.MISSING_STOCK_CODE, frame[STOCK_CODE].isna()),
        (RecordType.INVALID_DATE, frame[INVOICE_DATE].isna()),
        (RecordType.INVALID_QUANTITY, quantity.isna() | (quantity == 0) | np.isinf(quantity)),
        (RecordType.NON_PRODUCT, non_product),
        (RecordType.CANCELLATION, cancelled),
        (RecordType.NEGATIVE_ADJUSTMENT, quantity < 0),
        (RecordType.INVALID_PRICE, ~(frame[UNIT_PRICE] > 0)),
    ]
    labels = pd.Series(
        np.select(
            [condition.to_numpy(dtype=bool) for _, condition in conditions],
            [label.value for label, _ in conditions],
            default=RecordType.SALE.value,
        ),
        index=frame.index,
    )
    voided = find_voided_sales(
        frame,
        sales=labels == RecordType.SALE.value,
        cancels=(labels == RecordType.CANCELLATION.value) & (quantity < 0),
    )
    return labels.mask(voided, RecordType.VOIDED_SALE.value)


def clean_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    """Typed, labelled transactions with the same number of rows as the input."""
    frame = convert_types(raw.reset_index(drop=True))
    # Compared on business columns only, so the overlap between workbook sheets is caught.
    duplicated = frame.duplicated(subset=CANONICAL_COLUMNS, keep="first")
    frame[WEEK_START] = week_start(frame[INVOICE_DATE])
    frame[RECORD_TYPE] = classify_records(frame, duplicated).astype("category")
    return frame
