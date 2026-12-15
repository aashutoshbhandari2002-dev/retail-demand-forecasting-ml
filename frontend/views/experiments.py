import pandas as pd
import streamlit as st

from frontend import api_client as api
from frontend import charts
from frontend.shared import MODEL_HELP, choose_experiment, runs_table

METRICS = {"RMSE": ("rmse", False), "MAE": ("mae", False), "WAPE": ("wape", True)}
PERCENT = st.column_config.NumberColumn(format="percent")
UNITS = st.column_config.NumberColumn(format="%.1f")


def _within_experiment(experiment: dict) -> None:
    runs = runs_table(experiment)
    chosen = runs.set_index("model_name").loc[experiment["best_model"]]
    periods = experiment["periods"]
    st.success(
        f"**{chosen['label']}** was chosen: it has the lowest validation RMSE.",
        icon=":material/check_circle:",
    )
    label = st.segmented_control("Error measure", list(METRICS), default="RMSE") or "RMSE"
    metric, percent = METRICS[label]
    title = label if percent else f"{label} (units)"
    st.plotly_chart(charts.model_scores(runs, metric, title, percent), width="stretch")
    st.caption(
        f"Lower is better. Validation: {periods['validation_start']} to "
        f"{periods['validation_end']}. Test: {periods['test_start']} to {periods['test_end']}."
    )
    columns = {
        "label": "Model",
        "validation_rmse": "Validation RMSE",
        "validation_mae": "Validation MAE",
        "validation_wape": "Validation WAPE",
        "validation_bias": "Validation bias",
        "test_rmse": "Test RMSE",
        "test_mae": "Test MAE",
        "test_wape": "Test WAPE",
        "test_bias": "Test bias",
        "fit_seconds": "Fit time (s)",
    }
    st.dataframe(
        runs[list(columns)].rename(columns=columns),
        hide_index=True,
        width="stretch",
        column_config={
            name: PERCENT if "WAPE" in name or "bias" in name else UNITS
            for name in list(columns.values())[1:]
        },
    )
    st.caption(MODEL_HELP)
    with st.expander("Result of each validation period"):
        order = ["fold", "train_end", "start", "end", "products", "rmse", "mae", "wape", "bias"]
        folds = [
            {"model": run["label"], **{name: fold[name] for name in order}}
            for run in experiment["model_runs"]
            for fold in run["folds"]
        ]
        st.dataframe(pd.DataFrame(folds), hide_index=True, width="stretch")
    with st.expander("Model settings"):
        st.json({run["label"]: run["params"] for run in experiment["model_runs"]})


def _between_experiments() -> None:
    finished = [e for e in api.get("/experiments", limit=500)["items"] if e["status"] == "ready"]
    rows = []
    for item in finished:
        best = next(r for r in item["model_runs"] if r["model_name"] == item["best_model"])
        rows.append(
            {
                "Experiment": item["name"],
                "Chosen model": best["label"],
                "Weeks ahead": item["horizon"],
                "Validation periods": item["validation_folds"],
                "Validation RMSE": best["validation_rmse"],
                "Test RMSE": best["test_rmse"],
                "Test WAPE": best["test_wape"],
                "Products": item["summary"]["products_forecast"],
                "MLflow run": item["mlflow_run_id"] or "Not recorded",
            }
        )
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_config={
            "Validation RMSE": UNITS,
            "Test RMSE": UNITS,
            "Test WAPE": PERCENT,
        },
    )
    st.caption(
        "Only compare experiments that use the same dataset, forecast length and validation "
        "periods. Otherwise the errors describe different tasks."
    )


def render() -> None:
    experiment = choose_experiment()
    _within_experiment(experiment)
    st.subheader("All finished experiments")
    _between_experiments()
