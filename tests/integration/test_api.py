import pandas as pd
import pytest
from sqlalchemy.exc import OperationalError

from backend.app.api.dependencies import get_repository
from tests.conftest import csv_bytes, upload
from tests.factories import history, row, transactions

# --- Health and errors -----------------------------------------------------------------


def test_health(client):
    assert client.get("/health/live").json() == {"status": "ok"}
    assert client.get("/health/ready").json() == {"status": "ok"}


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (OperationalError("SELECT secret", {}, Exception("password")), 503),
        (KeyError("secret"), 500),
    ],
)
def test_internal_errors_do_not_leak_details(client, error, status):
    def broken():
        raise error

    client.app.dependency_overrides[get_repository] = broken
    try:
        response = client.get("/health/ready")
    finally:
        client.app.dependency_overrides.clear()
    assert response.status_code == status
    assert "secret" not in response.text and "password" not in response.text


# --- Upload ----------------------------------------------------------------------------


def test_upload_is_processed(dataset):
    assert dataset["status"] == "ready"
    assert dataset["row_count"] == 4 * 80 + 1
    assert dataset["last_week"] == "2011-07-11"


@pytest.mark.parametrize(
    ("content", "filename", "status"),
    [
        (b"", "empty.csv", 422),
        (b"hello", "notes.txt", 415),
        (b"not a workbook", "fake.xlsx", 415),
        (b"PK\x03\x04 zip pretending to be text", "fake.csv", 415),
        (b"a" * (2 << 20), "large.csv", 413),
    ],
)
def test_bad_files_are_refused(client, content, filename, status):
    before = client.get("/datasets").json()["total"]
    response = upload(client, content, filename)
    assert response.status_code == status
    assert response.json()["detail"]
    assert client.get("/datasets").json()["total"] == before


def test_unusable_content_fails_with_a_clear_message(client):
    content = csv_bytes(transactions(row()).drop(columns="Quantity"))
    created = upload(client, content).json()
    result = client.get(f"/datasets/{created['id']}").json()
    assert result["status"] == "failed"
    assert "Required columns are missing: quantity" in result["error_message"]
    assert client.get(f"/datasets/{created['id']}/profile").status_code == 409


def test_filename_cannot_escape_the_storage_folder(client):
    created = upload(client, csv_bytes(transactions(row())), "../../evil.csv").json()
    assert created["original_filename"] == "evil.csv"


# --- Dataset reads ---------------------------------------------------------------------


def test_unknown_dataset(client):
    assert client.get("/datasets/missing").status_code == 404


def test_pagination(client, dataset):
    page = client.get(f"/datasets/{dataset['id']}/products", params={"limit": 2, "offset": 2})
    assert page.json()["total"] == 4
    assert len(page.json()["items"]) == 2
    assert client.get("/datasets", params={"limit": 0}).status_code == 422


def test_profile(client, dataset):
    profile = client.get(f"/datasets/{dataset['id']}/profile").json()
    assert profile["quality"]["row_count"] == dataset["row_count"]
    assert profile["exploration"]["totals"]["products_sold"] == 4


def test_product_search_and_history(client, dataset):
    url = f"/datasets/{dataset['id']}/products"
    assert client.get(url, params={"search": "product 2"}).json()["total"] == 1
    assert client.get(url, params={"search": "%"}).json()["total"] == 0
    history_response = client.get(f"{url}/10002/history").json()
    total = sum(week["demand_units"] for week in history_response["weeks"])
    assert total == history_response["product"]["demand_units"]
    assert client.get(f"{url}/NOPE/history").status_code == 404


# --- Experiments and forecasts ---------------------------------------------------------


def test_experiment_results(experiment):
    assert experiment["status"] == "ready", experiment["error_message"]
    assert len(experiment["model_runs"]) == 5
    scores = [run["validation_wape"] for run in experiment["model_runs"]]
    assert scores == sorted(scores)
    assert experiment["best_model"] == experiment["model_runs"][0]["model_name"]
    assert experiment["periods"]["validation_end"] < experiment["periods"]["test_start"]


def test_experiment_is_tracked_in_mlflow(experiment, environment):
    import mlflow

    run = mlflow.get_run(experiment["mlflow_run_id"])
    assert run.data.tags["best_model"] == experiment["best_model"]
    child = experiment["model_runs"][0]
    logged = mlflow.get_run(child["mlflow_run_id"]).data.metrics
    assert logged["test_wape"] == pytest.approx(child["test_wape"])


def test_saved_model_reproduces_the_stored_forecast(client, experiment, dataset):
    import joblib
    import mlflow

    from ml.forecasting.features import features_at
    from ml.forecasting.panel import build_panel

    weeks = []
    for code in ("10000", "10001", "10002", "10003"):
        url = f"/datasets/{dataset['id']}/products/{code}/history"
        weeks += [{**week, "stock_code": code} for week in client.get(url).json()["weeks"]]
    frame = pd.DataFrame(weeks).assign(week_start=lambda f: pd.to_datetime(f["week_start"]))
    panel = build_panel(
        frame, pd.Timestamp(dataset["first_week"]), pd.Timestamp(dataset["last_week"])
    )
    model = joblib.load(mlflow.artifacts.download_artifacts(experiment["artifact_uri"]))
    predicted = model.predict(features_at(panel, len(panel.weeks) - 1, range(1, 5)))
    stored = client.get(f"/forecasts/{experiment['id']}").json()["items"]
    stored = sorted(stored, key=lambda item: (item["horizon"], item["stock_code"]))
    assert predicted.tolist() == pytest.approx([item["forecast_units"] for item in stored])


def test_forecasts(client, experiment, dataset):
    page = client.get(f"/forecasts/{experiment['id']}").json()
    assert page["total"] == 4 * 4
    assert all(item["week_start"] > dataset["last_week"] for item in page["items"])
    assert all(item["forecast_units"] >= 0 for item in page["items"])
    one = client.get(f"/forecasts/{experiment['id']}", params={"stock_code": "10001"}).json()
    assert [item["horizon"] for item in one["items"]] == [1, 2, 3, 4]


def test_forecast_for_unknown_product(client, experiment):
    response = client.get(f"/forecasts/{experiment['id']}", params={"stock_code": "NOPE"})
    assert response.status_code == 404
    assert "does not appear in the training data" in response.json()["detail"]


def test_holdout_predictions(client, experiment):
    rows = client.get(f"/experiments/{experiment['id']}/holdout-predictions/10001").json()
    assert len(rows) == 5 * 4


def test_experiment_list_can_be_filtered(client, experiment, dataset):
    found = client.get("/experiments", params={"dataset_id": dataset["id"]}).json()
    assert experiment["id"] in [item["id"] for item in found["items"]]
    assert client.get("/experiments", params={"dataset_id": "other"}).json()["total"] == 0


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({"dataset_id": "missing"}, 404),
        ({"horizon": 0}, 422),
        ({"models": ["crystal_ball"]}, 422),
        ({"unexpected": 1}, 422),
    ],
)
def test_invalid_training_requests(client, dataset, changes, status):
    body = {"dataset_id": dataset["id"], **changes}
    assert client.post("/experiments/train", json=body).status_code == status


def test_naive_baseline_is_always_included(client, dataset):
    body = {"dataset_id": dataset["id"], "models": ["moving_average"]}
    created = client.post("/experiments/train", json=body).json()
    runs = client.get(f"/experiments/{created['id']}").json()["model_runs"]
    assert {run["model_name"] for run in runs} == {"naive", "moving_average"}


def test_short_history_fails_with_an_explanation(client):
    created = upload(client, csv_bytes(history(weeks=20))).json()
    body = {"dataset_id": created["id"], "models": ["naive"]}
    started = client.post("/experiments/train", json=body).json()
    result = client.get(f"/experiments/{started['id']}").json()
    assert result["status"] == "failed"
    assert "complete weeks of data" in result["error_message"]
    assert client.get(f"/forecasts/{started['id']}").status_code == 409


def test_results_survive_an_mlflow_outage(client, dataset, monkeypatch):
    def unavailable(*args, **kwargs):
        raise ConnectionError("MLflow is down")

    monkeypatch.setattr("backend.app.services.experiments.log_experiment", unavailable)
    body = {"dataset_id": dataset["id"], "models": ["naive"]}
    started = client.post("/experiments/train", json=body).json()
    result = client.get(f"/experiments/{started['id']}").json()
    assert result["status"] == "ready"
    assert result["mlflow_run_id"] is None


# --- Inventory -------------------------------------------------------------------------


def test_recommendations(client, experiment):
    body = {
        "experiment_id": experiment["id"],
        "items": [
            {"stock_code": "10001", "current_stock": 0, "lead_time_days": 14},
            {"stock_code": "10002", "current_stock": 99999, "lead_time_days": 14},
            {"stock_code": "nope", "current_stock": 5, "lead_time_days": 14},
        ],
    }
    response = client.post("/inventory/recommendations", json=body)
    assert response.status_code == 200
    short, plenty, unknown = response.json()["recommendations"]
    assert short["reorder_now"] and short["suggested_order"] > 0
    assert not plenty["reorder_now"] and plenty["suggested_order"] == 0
    assert unknown["status"] == "no_forecast" and unknown["suggested_order"] is None


@pytest.mark.parametrize(
    "items",
    [
        [],
        [{"stock_code": "10001", "current_stock": -1, "lead_time_days": 14}],
        [{"stock_code": "", "current_stock": 1, "lead_time_days": 14}],
        [{"stock_code": "10001", "current_stock": 1, "lead_time_days": 14}] * 2,
    ],
)
def test_invalid_stock_figures(client, experiment, items):
    body = {"experiment_id": experiment["id"], "items": items}
    assert client.post("/inventory/recommendations", json=body).status_code == 422
