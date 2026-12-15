import pandas as pd
import streamlit as st

from frontend import api_client as api
from frontend import charts
from frontend.shared import choose_dataset, choose_product, product_history

SORTS = {
    "Sales value": "revenue",
    "Units of demand": "demand_units",
    "Units returned": "returned_units",
    "Number of orders": "order_count",
}


def render() -> None:
    dataset = choose_dataset()
    st.subheader("Top products")
    label = st.segmented_control("Rank by", list(SORTS), default="Sales value") or "Sales value"
    top = pd.DataFrame(
        api.get(f"/datasets/{dataset['id']}/products", sort=SORTS[label], limit=15)["items"]
    )
    if top.empty:
        st.warning("This dataset has no product sales.")
        return
    top["name"] = top["description"].fillna(top["stock_code"]).str.title()
    st.plotly_chart(charts.bars(top, "name", SORTS[label], label, horizontal=True), width="stretch")

    st.subheader("One product in detail")
    code = choose_product(dataset["id"])
    if code is None:
        return
    product, history = product_history(dataset, code)
    columns = st.columns(4)
    columns[0].metric("Units of demand", f"{product['demand_units']:,.0f}")
    columns[1].metric("Sales value", f"£{product['revenue']:,.0f}")
    columns[2].metric("Orders", f"{product['order_count']:,}")
    columns[3].metric("Return rate", f"{product['returned_units'] / product['demand_units']:.1%}")
    st.plotly_chart(
        charts.lines(
            history,
            "week_start",
            {"demand_units": ("Demand", charts.BLUE), "returned_units": ("Returns", charts.AQUA)},
            "Units per week",
        ),
        width="stretch",
    )
    st.caption(
        "Zero means nothing was sold that week. The data cannot show whether the product was "
        "out of stock or simply not bought."
    )
