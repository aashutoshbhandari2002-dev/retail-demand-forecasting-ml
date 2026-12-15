import pandas as pd
import streamlit as st

from frontend import api_client as api
from frontend.shared import choose_experiment

COLUMNS = ["stock_code", "current_stock", "lead_time_days", "on_order", "safety_stock"]
REQUIRED = COLUMNS[:3]
RESULT_COLUMNS = {
    "stock_code": "Product",
    "reorder_now": "Reorder now",
    "suggested_order": "Suggested order",
    "stock_position": "Stock + on order",
    "reorder_point": "Reorder point",
    "lead_time_demand": "Demand in lead time",
    "safety_stock": "Safety stock",
    "safety_stock_source": "Safety stock is",
    "forecast_weekly_average": "Forecast per week",
    "weeks_of_cover": "Weeks of cover",
}


def to_items(frame: pd.DataFrame) -> list[dict]:
    """Turn the edited table or uploaded file into API input, dropping empty cells."""
    missing = [column for column in REQUIRED if column not in frame.columns]
    if missing:
        raise api.ApiError(f"The stock file needs these columns: {', '.join(missing)}.")
    frame = frame[[column for column in COLUMNS if column in frame.columns]]
    frame = frame.dropna(subset=["stock_code"])
    incomplete = frame[frame[REQUIRED].isna().any(axis=1)]
    if len(incomplete):
        codes = ", ".join(incomplete["stock_code"].astype(str).head(5))
        raise api.ApiError(f"Fill in current stock and lead time for: {codes}.")
    return [
        {name: value for name, value in row.items() if pd.notna(value)}
        for row in frame.astype({"stock_code": str}).to_dict("records")
    ]


def _stock_input() -> pd.DataFrame:
    source = st.segmented_control(
        "Stock figures", ["Type them in", "Upload a CSV"], default="Type them in"
    )
    if source == "Upload a CSV":
        st.caption(f"Columns: {', '.join(COLUMNS)}. The last two are optional.")
        file = st.file_uploader("Stock file", type="csv")
        if file is None:
            return pd.DataFrame(columns=COLUMNS)
        try:
            return pd.read_csv(file, dtype={"stock_code": str})
        except (ValueError, UnicodeDecodeError) as error:
            raise api.ApiError("The stock file could not be read as a CSV.") from error
    empty = pd.DataFrame({name: pd.Series(dtype="float") for name in COLUMNS})
    return st.data_editor(
        empty.astype({"stock_code": "string"}),
        num_rows="dynamic",
        width="stretch",
        key="stock_table",
        column_config={
            "stock_code": st.column_config.TextColumn("Product code", required=True),
            "current_stock": st.column_config.NumberColumn("Current stock", min_value=0),
            "lead_time_days": st.column_config.NumberColumn(
                "Lead time (days)", min_value=0, max_value=365
            ),
            "on_order": st.column_config.NumberColumn("Already on order (optional)", min_value=0),
            "safety_stock": st.column_config.NumberColumn("Safety stock (optional)", min_value=0),
        },
    )


def _show(recommendations: list[dict]) -> None:
    results = pd.DataFrame(recommendations)
    usable = results[results["status"] == "ok"]
    if len(usable):
        to_order = int(usable["reorder_now"].astype(bool).sum())
        st.subheader(f"{to_order} of {len(usable)} products need an order")
        st.dataframe(
            usable[list(RESULT_COLUMNS)].round(1).rename(columns=RESULT_COLUMNS),
            hide_index=True,
            width="stretch",
        )
        if usable["extrapolated"].astype(bool).any():
            st.warning(
                "Some lead times reach beyond the forecast. The average forecast week was "
                "repeated to cover the gap, so treat those rows with extra care."
            )
        st.download_button(
            "Download as CSV", usable.to_csv(index=False), "replenishment.csv", "text/csv"
        )
    for row in results[results["status"] != "ok"].itertuples():
        st.warning(f"**{row.stock_code}**: {row.message}")


def render() -> None:
    experiment = choose_experiment()
    st.write(
        "Sales data does not contain stock levels, so recommendations need your own figures. "
        "Without them, use the **Demand forecasts** page."
    )
    stock = _stock_input()
    left, right = st.columns(2)
    service = left.slider(
        "Service level (%)", 50, 99, 95, help="Higher values hold more safety stock."
    )
    review = right.number_input("Days between orders", 1, 90, 7)
    if st.button("Calculate", type="primary"):
        items = to_items(stock)
        if not items:
            st.warning("Add at least one product first.")
        else:
            body = {
                "experiment_id": experiment["id"],
                "items": items,
                "service_level": service / 100,
                "review_period_days": review,
            }
            response = api.request("POST", "/inventory/recommendations", json=body)
            _show(response["recommendations"])
    with st.expander("How the figures are calculated"):
        st.markdown(
            """
- **Demand in lead time**: forecast demand until a new order would arrive.
- **Safety stock**: z × weekly demand variability × √(lead time in weeks), or your own figure.
- **Reorder point**: demand in lead time + safety stock.
- **Suggested order**: when stock plus units on order is at or below the reorder point, enough
  to cover the lead time and the days between orders, plus safety stock.

Variability is the standard deviation of the last 26 weeks. The formula assumes roughly normal,
independent weekly demand and a reliable lead time. Pack sizes and minimum orders are not included.
"""
        )
