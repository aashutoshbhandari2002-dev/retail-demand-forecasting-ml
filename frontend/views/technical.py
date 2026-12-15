import streamlit as st

from frontend import api_client as api


def render() -> None:
    api.get("/health/ready")
    st.success("The API and database are responding.", icon=":material/check_circle:")
    st.subheader("How it fits together")
    st.graphviz_chart(
        """
digraph {
  rankdir=LR
  node [shape=box style="rounded,filled" fillcolor="#f5f7fa" color="#b6d5f8" fontname="Helvetica"]
  Browser -> "Streamlit dashboard" -> "FastAPI" -> "PostgreSQL"
  "FastAPI" -> "Data and ML services" -> "MLflow"
  "Data and ML services" -> "PostgreSQL"
}
""",
        width="stretch",
    )
    st.subheader("Method in short")
    st.markdown(
        """
- **Target**: units sold per product per week, excluding orders cancelled in the same week.
  Returns are reported separately.
- **No leakage**: features read only weeks up to the forecast date, and every test period comes
  after its training data.
- **Selection**: lowest average RMSE over rolling validation periods. The final test period
  plays no part in the choice.
- **Reference**: every experiment includes a naive forecast, because a model is only useful if
  it beats repeating last week.
"""
    )
    st.subheader("Known limits")
    st.markdown(
        """
- Sales are not the same as demand when a product was out of stock, and the data cannot show that.
- About two years of history gives a model only one earlier example of each season.
- Forecasts are single estimates without a prediction interval.
- This is a portfolio application for local use. It has no user accounts.
"""
    )
    st.subheader("Data source")
    st.markdown(
        "Sample data: Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. "
        "[doi.org/10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D), CC BY 4.0."
    )
    st.caption(f"API address: {api.API_URL}. Interactive API documentation is at /docs.")
