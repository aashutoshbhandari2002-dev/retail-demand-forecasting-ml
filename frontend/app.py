"""Dashboard entry point. Run with: python -m streamlit run frontend/app.py"""

import streamlit as st

from frontend.api_client import ApiError
from frontend.views import (
    data_quality,
    experiments,
    exploration,
    forecasts,
    inventory,
    overview,
    products,
    technical,
    training,
    upload,
)

st.set_page_config(
    page_title="Retail demand forecasting", page_icon=":material/insights:", layout="wide"
)


def page(view, title: str, icon: str, path: str, default: bool = False):
    def show() -> None:
        st.title(title)
        try:
            view.render()
        except ApiError as error:
            st.error(str(error), icon=":material/error:")

    return st.Page(show, title=title, icon=f":material/{icon}:", url_path=path, default=default)


st.navigation(
    {
        "": [page(overview, "Overview", "home", "overview", default=True)],
        "Data": [
            page(upload, "Dataset upload", "upload_file", "upload"),
            page(data_quality, "Data quality", "fact_check", "data-quality"),
            page(exploration, "Exploratory analysis", "monitoring", "exploration"),
            page(products, "Product performance", "inventory_2", "products"),
        ],
        "Forecasting": [
            page(training, "Model training", "model_training", "training"),
            page(experiments, "Experiment comparison", "compare", "experiments"),
            page(forecasts, "Demand forecasts", "trending_up", "forecasts"),
            page(inventory, "Inventory recommendations", "local_shipping", "inventory"),
        ],
        "About": [page(technical, "Technical information", "info", "technical")],
    }
).run()
