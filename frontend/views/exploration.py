import pandas as pd
import streamlit as st

from frontend import api_client as api
from frontend import charts
from frontend.shared import choose_dataset


def render() -> None:
    dataset = choose_dataset()
    data = api.get(f"/datasets/{dataset['id']}/profile")["exploration"]
    totals = data["totals"]
    columns = st.columns(4)
    columns[0].metric("Units of demand", f"{totals['demand_units']:,.0f}")
    columns[1].metric("Units returned", f"{totals['returned_units']:,.0f}")
    columns[2].metric("Sales value", f"£{totals['revenue'] / 1e6:,.2f}m")
    columns[3].metric("Products sold", f"{totals['products_sold']:,}")
    if not data["weekly"]:
        st.warning("This dataset has no sales to analyse.")
        return

    st.subheader("Demand and returns over time")
    grain = st.segmented_control("Show by", ["Week", "Day"], default="Week")
    if grain == "Day":
        daily = pd.DataFrame(data["daily"])
        figure = charts.lines(
            daily, "date", {"demand_units": ("Demand", charts.BLUE)}, "Units per day"
        )
    else:
        weekly = pd.DataFrame(data["weekly"])
        figure = charts.lines(
            weekly,
            "week_start",
            {"demand_units": ("Demand", charts.BLUE), "returned_units": ("Returns", charts.AQUA)},
            "Units per week",
        )
        st.caption("The first and last weeks may be part-recorded. They are not used for training.")
    st.plotly_chart(figure, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Average demand by weekday")
        weekday = pd.DataFrame(data["weekday_average"])
        st.plotly_chart(
            charts.bars(weekday, "weekday", "demand_units", "Units per day"), width="stretch"
        )
    with right:
        st.subheader("Sales value by country")
        countries = pd.DataFrame(data["countries"])
        home = countries.iloc[0]
        share = home["revenue"] / countries["revenue"].sum()
        st.caption(
            f"{home['country']} makes up {share:.0%} of sales. The chart shows the next ten."
        )
        st.plotly_chart(
            charts.bars(
                countries.iloc[1:11], "country", "revenue", "Sales value (£)", horizontal=True
            ),
            width="stretch",
        )
    with st.expander("All countries as a table"):
        columns = ["country", "orders", "demand_units", "revenue"]
        st.dataframe(countries[columns], hide_index=True, width="stretch")
