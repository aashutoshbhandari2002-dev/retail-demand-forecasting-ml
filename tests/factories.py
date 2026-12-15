"""Small synthetic inputs. Their purpose is to exercise code, never to report results."""

from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = [
    "Invoice", "StockCode", "Description", "Quantity",
    "InvoiceDate", "Price", "Customer ID", "Country",
]  # fmt: skip


def row(
    invoice="500001", code="85123A", quantity=6, date="2010-03-02 10:00:00",
    price=2.5, customer="13085", description="LANTERN", country="United Kingdom",
):  # fmt: skip
    return (invoice, code, description, quantity, date, price, customer, country)


def transactions(*rows) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=COLUMNS)


def history(weeks: int = 80, products: int = 4, seed: int = 7) -> pd.DataFrame:
    """Transactions for several products, one sale per product per week."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2010-01-04 09:00:00")
    rows, invoice = [], 500000
    for product in range(products):
        level = 20 * (product + 1)
        for week in range(weeks):
            invoice += 1
            season = 1 + 0.4 * np.sin(2 * np.pi * week / 52)
            rows.append(
                row(
                    invoice=str(invoice),
                    code=f"1000{product}",
                    description=f"PRODUCT {product}",
                    quantity=int(rng.poisson(level * season)) + 1,
                    date=str(start + pd.Timedelta(weeks=week, days=int(rng.integers(0, 5)))),
                )
            )
    # A Sunday sale completes the final week.
    end = start + pd.Timedelta(weeks=weeks - 1, days=6)
    rows.append(row(invoice=str(invoice + 1), code="10000", quantity=1, date=str(end)))
    return transactions(*rows)
