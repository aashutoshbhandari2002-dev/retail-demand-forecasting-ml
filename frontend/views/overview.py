import pandas as pd
import streamlit as st

from frontend import api_client as api
from frontend.shared import runs_table


def render() -> None:
    st.write(
        "Upload retail transactions, check their quality, compare forecasting models and "
        "plan replenishment for the weeks ahead."
    )
    datasets = api.get("/datasets", limit=500)["items"]
    experiments = api.get("/experiments", limit=500)["items"]
    ready = [item for item in datasets if item["status"] == "ready"]
    finished = [item for item in experiments if item["status"] == "ready"]
    if not ready:
        st.info("Start on the **Dataset upload** page.")
        return

    latest = ready[0]
    profile = api.get(f"/datasets/{latest['id']}/profile")
    totals = profile["exploration"]["totals"]
    st.subheader(f"Latest dataset: {latest['name']}")
    columns = st.columns(4)
    columns[0].metric("Transactions", f"{latest['row_count']:,}")
    columns[1].metric("Products sold", f"{totals['products_sold']:,}")
    columns[2].metric("Units of demand", f"{totals['demand_units']:,.0f}")
    columns[3].metric("Complete weeks", profile["quality"]["complete_weeks"]["count"])

    if not finished:
        st.info("The data is ready. Train models on the **Model training** page.")
        return
    best = finished[0]
    runs = runs_table(best).set_index("model_name")
    chosen, naive = runs.loc[best["best_model"]], runs.loc["naive"]
    st.subheader(f"Latest experiment: {best['name']}")
    columns = st.columns(4)
    columns[0].metric("Chosen model", chosen["label"].split(" (")[0])
    columns[1].metric("Test RMSE", f"{chosen['test_rmse']:,.1f} units")
    if pd.notna(chosen["test_wape"]):
        columns[2].metric(
            "Test WAPE",
            f"{chosen['test_wape']:.1%}",
            f"{100 * (chosen['test_wape'] - naive['test_wape']):+.1f} points vs naive",
            delta_color="inverse",
        )
    columns[3].metric("Products forecast", f"{best['summary']['products_forecast']:,}")
    periods = best["periods"]
    st.caption(
        f"Measured on weeks {periods['test_start']} to {periods['test_end']}, which no model saw "
        "during training or selection."
    )
