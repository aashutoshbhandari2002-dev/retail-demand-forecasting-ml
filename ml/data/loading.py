"""Read CSV and XLSX transaction files into a frame with canonical column names."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ml.data.schema import CANONICAL_COLUMNS, COLUMN_ALIASES

SUPPORTED_EXTENSIONS = {".csv", ".xlsx"}
SOURCE_SHEET = "source_sheet"


class DatasetError(ValueError):
    """The file cannot be used. The message is written for the person uploading it."""


def normalise_column(name: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def rename_to_canonical(frame: pd.DataFrame) -> pd.DataFrame:
    """Map known aliases onto canonical names and fail clearly if any are missing."""
    mapping: dict[object, str] = {}
    for column in frame.columns:
        target = COLUMN_ALIASES.get(normalise_column(column))
        if target is None:
            continue
        if target in mapping.values():
            raise DatasetError(f"More than one column maps to '{target}'. Keep only one of them.")
        mapping[column] = target

    missing = [column for column in CANONICAL_COLUMNS if column not in mapping.values()]
    if missing:
        raise DatasetError(
            f"Required columns are missing: {', '.join(missing)}. "
            f"Columns found: {', '.join(map(str, frame.columns)) or 'none'}."
        )
    return frame.rename(columns=mapping)[CANONICAL_COLUMNS]


def _read_csv(path: Path) -> pd.DataFrame:
    # Everything is read as text: "00123" must stay a product code and one bad value must
    # not change the type of a whole column. Types are converted during cleaning.
    options = {"dtype": "string", "keep_default_na": False, "na_values": [""]}
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **options)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1252", **options)


def load_transactions(path: Path) -> pd.DataFrame:
    """Load every row of every sheet, unchanged apart from column names."""
    path = Path(path)
    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DatasetError(f"Unsupported file type '{extension}'. Upload a CSV or XLSX file.")
    if path.stat().st_size == 0:
        raise DatasetError("The file is empty.")

    try:
        if extension == ".csv":
            sheets = {"csv": _read_csv(path)}
        else:
            # calamine parses the one-million-row workbook far faster than openpyxl.
            sheets = pd.read_excel(path, sheet_name=None, engine="calamine")
    except pd.errors.EmptyDataError as error:
        raise DatasetError("The file is empty.") from error
    except Exception as error:
        raise DatasetError(
            "The file could not be read. Check that it is a valid CSV or XLSX file."
        ) from error

    frames = [
        rename_to_canonical(frame).assign(**{SOURCE_SHEET: str(name)})
        for name, frame in sheets.items()
        if len(frame.columns)
    ]
    if not frames or not sum(map(len, frames)):
        raise DatasetError("The file has no data rows.")
    return pd.concat(frames, ignore_index=True)
