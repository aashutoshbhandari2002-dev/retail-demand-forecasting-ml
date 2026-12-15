"""Helpers used by several views."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend import api_client as api

MODEL_HELP = (
    "RMSE chooses the model. WAPE is total error as a share of total demand. "
    "Bias shows systematic over-forecasting (+) or under-forecasting (−)."
)


def choose_dataset() -> dict:
    """Pick a processed dataset, or stop the page with guidance when there is none."""
    ready = [item for item in api.get("/datasets", limit=500)["items"] if item["status"] == "ready"]
    if not ready:
        st.info("No dataset is ready yet. Add one on the **Dataset upload** page.")
        st.stop()
    return _choose("Dataset", ready, "dataset_id")


def choose_experiment() -> dict:
    """Pick a finished experiment, or stop the page with guidance when there is none."""
    items = api.get("/experiments", limit=500)["items"]
    ready = [item for item in items if item["status"] == "ready"]
    if not ready:
        st.info("No finished experiment yet. Start one on the **Model training** page.")
        st.stop()
    return _choose("Experiment", ready, "experiment_id")


def _choose(label: str, items: list[dict], key: str) -> dict:
    """The choice is kept in session state, so it follows the user between pages."""
    by_id = {item["id"]: item for item in items}
    ids = list(by_id)
    current = st.session_state.get(key)
    chosen = st.selectbox(
        label,
        ids,
        index=ids.index(current) if current in by_id else 0,
        format_func=lambda item_id: (
            f"{by_id[item_id]['name']} ({by_id[item_id]['created_at'][:16].replace('T', ' ')})"
        ),
    )
    st.session_state[key] = chosen
    return by_id[chosen]


def choose_product(dataset_id: str) -> str | None:
    search = st.text_input("Find a product", placeholder="Product code or part of its name")
    found = api.get(f"/datasets/{dataset_id}/products", search=search.strip(), limit=50)
    if not found["items"]:
        st.warning("No product matches that search.")
        return None
    names = {item["stock_code"]: item["description"] or "No description" for item in found["items"]}
    if found["total"] > len(names):
        st.caption(f"Showing the top {len(names)} of {found['total']:,} matches by revenue.")
    return st.selectbox("Product", list(names), format_func=lambda code: f"{code} · {names[code]}")


def product_history(dataset: dict, stock_code: str) -> tuple[dict, pd.DataFrame]:
    """Weekly history with the weeks of no sales filled in as zero."""
    result = api.get(f"/datasets/{dataset['id']}/products/{stock_code}/history")
    frame = pd.DataFrame(result["weeks"])
    frame["week_start"] = pd.to_datetime(frame["week_start"])
    frame = frame.set_index("week_start")
    # Only complete weeks: a part-recorded week looks like a fall in demand.
    last = dataset["last_week"] or frame.index.max()
    weeks = pd.date_range(frame.index.min(), last, freq="7D", name="week_start")
    return result["product"], frame.reindex(weeks, fill_value=0).reset_index()


def runs_table(experiment: dict) -> pd.DataFrame:
    return pd.DataFrame(experiment["model_runs"])
