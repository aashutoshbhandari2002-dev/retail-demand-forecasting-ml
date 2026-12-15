import pandas as pd
import streamlit as st

from frontend import api_client as api
from frontend import charts
from frontend.shared import choose_experiment, choose_product, product_history


@st.cache_data(show_spinner="Collecting forecasts", max_entries=5)
def _all_forecasts(experiment_id: str) -> pd.DataFrame:
    """Finished experiments never change, so this is safe to cache."""
    return pd.DataFrame(api.get_all(f"/forecasts/{experiment_id}"))


def _product_forecast(experiment: dict, dataset: dict, model_label: str) -> None:
    code = choose_product(dataset["id"])
    if code is None:
        return
    try:
        rows = api.get(f"/forecasts/{experiment['id']}", stock_code=code)["items"]
    except api.ApiError as error:
        st.warning(str(error), icon=":material/block:")
        return
    forecast = pd.DataFrame(rows)
    _, history = product_history(dataset, code)
    holdout = pd.DataFrame(
        api.get(f"/experiments/{experiment['id']}/holdout-predictions/{code}"),
        columns=["model_name", "week_start", "actual", "predicted"],
    )
    holdout = holdout[holdout["model_name"] == experiment["best_model"]]
    st.plotly_chart(
        charts.history_and_forecast(history, forecast, holdout, model_label), width="stretch"
    )
    st.caption(
        "Orange points were predicted without seeing those weeks, so their distance from the "
        "black line shows how far off this product's forecasts can be."
    )
    table = forecast[["week_start", "forecast_units"]].round(1)
    st.dataframe(
        table.rename(columns={"week_start": "Week starting", "forecast_units": "Forecast units"}),
        hide_index=True,
    )


def render() -> None:
    experiment = choose_experiment()
    dataset = api.get(f"/datasets/{experiment['dataset_id']}")
    summary, periods = experiment["summary"], experiment["periods"]
    runs = {run["model_name"]: run for run in experiment["model_runs"]}
    chosen = runs[experiment["best_model"]]
    excluded = summary["products_total"] - summary["products_forecast"]

    columns = st.columns(4)
    columns[0].metric("Products forecast", f"{summary['products_forecast']:,}")
    columns[1].metric("Not forecast", f"{excluded:,}")
    columns[2].metric("Weeks covered", experiment["horizon"])
    columns[3].metric("Chosen model", chosen["label"].split(" (")[0])
    st.caption(
        f"Forecast for weeks starting {periods['forecast_start']} to {periods['forecast_end']}."
    )
    st.info(
        "Use these as estimates. They assume recent patterns continue, and do not know about "
        "promotions, price changes, new customers or stock shortages.",
        icon=":material/info:",
    )

    st.subheader("Forecast for one product")
    _product_forecast(experiment, dataset, chosen["label"])

    st.subheader("All forecasts")
    # Thousands of rows, so they are collected only when asked for.
    if st.button("Prepare CSV of every product"):
        st.download_button(
            "Download CSV",
            _all_forecasts(experiment["id"]).to_csv(index=False),
            file_name="demand_forecasts.csv",
            mime="text/csv",
            type="primary",
        )
    with st.expander(f"Why {excluded:,} products were not forecast"):
        page = api.get(f"/experiments/{experiment['id']}/ineligible-products", limit=500)
        counts = summary["products_ineligible"]
        st.write(
            "; ".join(f"{name.replace('_', ' ')}: {count:,}" for name, count in counts.items())
        )
        st.dataframe(page["items"], hide_index=True, width="stretch")
        if page["total"] > len(page["items"]):
            st.caption(f"Showing the first {len(page['items'])} of {page['total']:,}.")
