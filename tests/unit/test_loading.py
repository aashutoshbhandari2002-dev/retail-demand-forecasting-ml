import pandas as pd
import pytest

from ml.data.loading import DatasetError, load_transactions, rename_to_canonical
from ml.data.schema import CANONICAL_COLUMNS
from tests.factories import row, transactions


def test_accepts_workbook_and_documentation_column_names():
    frame = transactions(row())
    documented = frame.rename(
        columns={"Invoice": "InvoiceNo", "Price": "UnitPrice", "Customer ID": "CustomerID"}
    )
    assert list(rename_to_canonical(frame).columns) == CANONICAL_COLUMNS
    assert list(rename_to_canonical(documented).columns) == CANONICAL_COLUMNS


def test_missing_columns_are_named():
    with pytest.raises(DatasetError, match="quantity, unit_price"):
        rename_to_canonical(transactions(row()).drop(columns=["Quantity", "Price"]))


def test_ambiguous_columns_are_rejected():
    with pytest.raises(DatasetError, match="More than one column"):
        rename_to_canonical(transactions(row()).assign(UnitPrice=1.0))


def test_empty_file(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_bytes(b"")
    with pytest.raises(DatasetError, match="empty"):
        load_transactions(path)


def test_header_without_rows(tmp_path):
    path = tmp_path / "header.csv"
    transactions().to_csv(path, index=False)
    with pytest.raises(DatasetError, match="no data rows"):
        load_transactions(path)


def test_unsupported_and_corrupt_files(tmp_path):
    text = tmp_path / "data.txt"
    text.write_text("x")
    with pytest.raises(DatasetError, match="Unsupported file type"):
        load_transactions(text)
    fake = tmp_path / "fake.xlsx"
    fake.write_bytes(b"not a workbook")
    with pytest.raises(DatasetError, match="could not be read"):
        load_transactions(fake)


def test_csv_keeps_leading_zeros_in_product_codes(tmp_path):
    path = tmp_path / "data.csv"
    transactions(row(code="00123")).to_csv(path, index=False)
    assert load_transactions(path)["stock_code"].tolist() == ["00123"]


def test_all_workbook_sheets_are_combined(tmp_path):
    path = tmp_path / "data.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        transactions(row()).to_excel(writer, sheet_name="A", index=False)
        transactions(row(invoice="500002")).to_excel(writer, sheet_name="B", index=False)
    frame = load_transactions(path)
    assert len(frame) == 2
    assert set(frame["source_sheet"]) == {"A", "B"}
