"""Canonical column names, accepted aliases and data-treatment rules.

Everything that is a *decision about the data* lives here, so it can be reviewed in
one place and is never buried in processing code.
"""

from __future__ import annotations

import re
from enum import StrEnum

INVOICE = "invoice_no"
STOCK_CODE = "stock_code"
DESCRIPTION = "description"
QUANTITY = "quantity"
INVOICE_DATE = "invoice_date"
UNIT_PRICE = "unit_price"
CUSTOMER_ID = "customer_id"
COUNTRY = "country"

CANONICAL_COLUMNS = [
    INVOICE,
    STOCK_CODE,
    DESCRIPTION,
    QUANTITY,
    INVOICE_DATE,
    UNIT_PRICE,
    CUSTOMER_ID,
    COUNTRY,
]

# The UCI workbook calls these "Invoice", "Price" and "Customer ID", while its
# documentation says "InvoiceNo", "UnitPrice" and "CustomerID". Both are accepted.
# Keys are lower-cased with every non-alphanumeric character removed.
COLUMN_ALIASES = {
    "invoice": INVOICE,
    "invoiceno": INVOICE,
    "invoicenumber": INVOICE,
    "stockcode": STOCK_CODE,
    "sku": STOCK_CODE,
    "productid": STOCK_CODE,
    "description": DESCRIPTION,
    "productdescription": DESCRIPTION,
    "quantity": QUANTITY,
    "qty": QUANTITY,
    "invoicedate": INVOICE_DATE,
    "date": INVOICE_DATE,
    "unitprice": UNIT_PRICE,
    "price": UNIT_PRICE,
    "customerid": CUSTOMER_ID,
    "country": COUNTRY,
}


class RecordType(StrEnum):
    """Exactly one label per source row. Rows are labelled, never deleted."""

    SALE = "sale"
    VOIDED_SALE = "voided_sale"
    CANCELLATION = "cancellation"
    NEGATIVE_ADJUSTMENT = "negative_adjustment"
    INVALID_PRICE = "invalid_price"
    NON_PRODUCT = "non_product"
    DUPLICATE = "duplicate"
    INVALID_QUANTITY = "invalid_quantity"
    INVALID_DATE = "invalid_date"
    MISSING_STOCK_CODE = "missing_stock_code"


TREATMENTS: dict[RecordType, str] = {
    RecordType.SALE: "Counted as demand.",
    RecordType.VOIDED_SALE: (
        "Sale fully cancelled by the same customer in the same week. Excluded from demand "
        "because it was an order-entry correction, not customer demand."
    ),
    RecordType.CANCELLATION: (
        "Invoice number starts with C. Excluded from demand, counted as returned units."
    ),
    RecordType.NEGATIVE_ADJUSTMENT: (
        "Negative quantity without a C invoice (stock write-offs, corrections). "
        "Excluded from demand and from returns."
    ),
    RecordType.INVALID_PRICE: (
        "Positive quantity with a missing, zero or negative price (samples, stock corrections). "
        "Excluded from demand because no purchase took place."
    ),
    RecordType.NON_PRODUCT: (
        "Postage, fees, manual entries, vouchers and test codes. Excluded from product analysis."
    ),
    RecordType.DUPLICATE: (
        "Exact copy of an earlier row in every column. The first occurrence is kept."
    ),
    RecordType.INVALID_QUANTITY: "Quantity is missing, zero or not a number. Excluded.",
    RecordType.INVALID_DATE: "Invoice date is missing or unreadable. Excluded.",
    RecordType.MISSING_STOCK_CODE: "No product identifier, so demand cannot be attributed.",
}

# Service and administrative codes found by inspecting the dataset. This is an explicit
# exclusion list, not a "must be five digits" rule, so other retailers' SKU formats work.
NON_PRODUCT_CODES = frozenset(
    {
        "POST", "DOT", "M", "D", "S", "B", "C2", "C3", "CRUK",
        "BANK CHARGES", "AMAZONFEE", "ADJUST", "ADJUST2",
    }
)  # fmt: skip
NON_PRODUCT_PATTERN = re.compile(r"^(GIFT(_.*)?|TEST\d*)$")


def is_non_product(code: str) -> bool:
    return code in NON_PRODUCT_CODES or bool(NON_PRODUCT_PATTERN.match(code))
