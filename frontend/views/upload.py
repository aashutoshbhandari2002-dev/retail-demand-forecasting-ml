import streamlit as st

from frontend import api_client as api

LABELS = {"queued": "Waiting", "running": "Processing", "ready": "Ready", "failed": "Failed"}


@st.fragment(run_every="4s")
def _dataset_list() -> None:
    """Refreshes by itself, so progress appears without reloading the page."""
    items = api.get("/datasets", limit=500)["items"]
    if not items:
        st.caption("Nothing uploaded yet.")
        return
    st.dataframe(
        [
            {
                "Name": item["name"],
                "Status": LABELS[item["status"]],
                "Rows": item["row_count"],
                "Size (MB)": round(item["size_bytes"] / 2**20, 1),
                "Uploaded": item["created_at"][:16].replace("T", " "),
                "Problem": item["error_message"] or "",
            }
            for item in items
        ],
        hide_index=True,
        width="stretch",
    )


def render() -> None:
    st.write("Upload a CSV or XLSX file with one row per product line on an invoice.")
    with st.expander("Which columns are needed?"):
        st.markdown(
            "`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, "
            "`CustomerID`, `Country`. The UCI workbook's own names (`Invoice`, `Price`, "
            "`Customer ID`) work too. Dates such as 05/03/2010 are read day first."
        )
    with st.form("upload", clear_on_submit=True):
        file = st.file_uploader("Transaction file", type=["csv", "xlsx"])
        name = st.text_input("Name (optional)", max_chars=200)
        submitted = st.form_submit_button("Upload", type="primary")
    if submitted:
        if file is None:
            st.warning("Choose a file first.")
        else:
            with st.spinner("Uploading"):
                created = api.upload(file, name)
            st.success(f"**{created['name']}** was uploaded and is now being processed.")
    st.subheader("Datasets")
    _dataset_list()
