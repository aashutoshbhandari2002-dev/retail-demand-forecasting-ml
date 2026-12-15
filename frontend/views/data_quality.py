import pandas as pd
import streamlit as st

from frontend import api_client as api
from frontend.shared import choose_dataset

# Column order is always explicit: PostgreSQL's JSONB does not keep the order of keys.
LABEL_COLUMNS = {
    "record_type": "Label",
    "count": "Rows",
    "percent": "% of rows",
    "units": "Units",
    "treatment": "Treatment",
}
MISSING_COLUMNS = {"column": "Column", "count": "Missing", "percent": "% of rows"}


def render() -> None:
    dataset = choose_dataset()
    quality = api.get(f"/datasets/{dataset['id']}/profile")["quality"]
    types = pd.DataFrame(quality["record_types"])
    sales = types.loc[types["record_type"] == "sale"].iloc[0]
    columns = st.columns(4)
    columns[0].metric("Rows in file", f"{quality['row_count']:,}")
    columns[1].metric("Used as demand", f"{sales['percent']:.1f}%")
    columns[2].metric("Duplicate rows", f"{quality['duplicates']['total']:,}")
    columns[3].metric("Cancellation rows", f"{quality['raw_checks']['cancellation_invoices']:,}")

    dates, weeks = quality["date_range"], quality["complete_weeks"]
    if weeks["count"]:
        st.caption(
            f"Data runs from {dates['first'][:10]} to {dates['last'][:10]}. Part-recorded weeks at "
            f"either end are left out, which keeps {weeks['count']} complete weeks."
        )

    st.subheader("How every row was treated")
    st.write("No rows are deleted. Each one gets a single label, and only sales count as demand.")
    shown = types[types["count"] > 0].assign(
        record_type=lambda f: f["record_type"].str.replace("_", " ").str.capitalize()
    )
    st.dataframe(
        shown[list(LABEL_COLUMNS)].rename(columns=LABEL_COLUMNS),
        hide_index=True,
        width="stretch",
        column_config={
            "Rows": st.column_config.NumberColumn(format="localized"),
            "Units": st.column_config.NumberColumn(format="localized"),
            "Treatment": st.column_config.TextColumn(width="large"),
        },
    )
    duplicates = quality["duplicates"]
    if duplicates["between_sheets"]:
        st.info(
            f"{duplicates['between_sheets']:,} of the duplicates exist because the workbook's "
            "sheets cover overlapping dates."
        )

    left, right = st.columns(2)
    left.subheader("Missing values")
    left.dataframe(
        pd.DataFrame(quality["missing_values"])[list(MISSING_COLUMNS)].rename(
            columns=MISSING_COLUMNS
        ),
        hide_index=True,
        width="stretch",
    )
    right.subheader("Checks on the raw file")
    right.dataframe(
        [
            {"Check": name.replace("_", " ").capitalize(), "Rows": count}
            for name, count in quality["raw_checks"].items()
        ],
        hide_index=True,
        width="stretch",
    )
    right.caption("One row can fail several checks, so these can add up to more than the labels.")
