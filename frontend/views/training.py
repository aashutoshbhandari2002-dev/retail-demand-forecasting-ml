import streamlit as st

from frontend import api_client as api
from frontend.shared import choose_dataset

MODELS = {
    "naive": "Naive (last week)",
    "seasonal_naive": "Seasonal naive (same week last year)",
    "moving_average": "Moving average (8 weeks)",
    "hist_gradient_boosting": "Histogram gradient boosting (scikit-learn)",
    "xgboost": "XGBoost",
}


@st.fragment(run_every="4s")
def _recent() -> None:
    items = api.get("/experiments", limit=10)["items"]
    if not items:
        st.caption("No experiments yet.")
        return
    labels = {"queued": "Waiting", "running": "Training", "ready": "Finished", "failed": "Failed"}
    st.dataframe(
        [
            {
                "Experiment": item["name"],
                "Status": labels[item["status"]],
                "Progress": item["progress"] or item["error_message"] or "",
                "Chosen model": MODELS.get(item["best_model"], ""),
                "Started": item["created_at"][:16].replace("T", " "),
            }
            for item in items
        ],
        hide_index=True,
        width="stretch",
    )


def render() -> None:
    dataset = choose_dataset()
    st.write(
        "Each model is tested on several past periods it has not seen. The one with the lowest "
        "validation RMSE is checked once on the final weeks, then retrained on everything to "
        "forecast ahead."
    )
    with st.form("train"):
        name = st.text_input("Experiment name (optional)", max_chars=200)
        left, right = st.columns(2)
        horizon = left.slider("Weeks to forecast", 1, 12, 4)
        folds = right.slider("Validation periods", 1, 6, 3)
        models = st.multiselect(
            "Models to compare",
            list(MODELS),
            default=list(MODELS),
            format_func=MODELS.get,
            help="The naive forecast is always included as the reference.",
        )
        submitted = st.form_submit_button("Start training", type="primary")
    if submitted:
        if not models:
            st.warning("Choose at least one model.")
        else:
            body = {
                "dataset_id": dataset["id"],
                "name": name,
                "horizon": horizon,
                "validation_folds": folds,
                "models": models,
            }
            api.request("POST", "/experiments/train", json=body)
            st.success("Training started. A large dataset takes several minutes.")
    st.subheader("Recent experiments")
    _recent()
