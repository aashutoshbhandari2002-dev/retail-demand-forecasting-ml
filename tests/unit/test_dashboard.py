"""Run each dashboard page against a fake API and check that nothing crashes."""

import httpx
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from frontend import api_client
from frontend.views.inventory import to_items

PAGES = [
    "overview", "upload", "data_quality", "exploration", "products",
    "training", "experiments", "forecasts", "inventory", "technical",
]  # fmt: skip


def run_page(name: str) -> AppTest:
    source = f"from frontend.views import {name}\n{name}.render()"
    return AppTest.from_string(source, default_timeout=60).run()


@pytest.fixture
def live_api(client, experiment, monkeypatch):
    """Send dashboard requests to the real application without opening a network port."""

    def request(method, url, timeout=None, **options):
        return client.request(method, url.removeprefix(api_client.API_URL), **options)

    monkeypatch.setattr(api_client.client, "request", request)


@pytest.mark.parametrize("name", PAGES)
def test_pages_render_with_data(live_api, name):
    page = run_page(name)
    assert not page.exception, page.exception


@pytest.mark.parametrize("name", PAGES[:-1])
def test_pages_explain_an_empty_installation(monkeypatch, name):
    empty = {"items": [], "total": 0, "limit": 500, "offset": 0}
    monkeypatch.setattr(
        api_client.client, "request", lambda *args, **kwargs: httpx.Response(200, json=empty)
    )
    page = run_page(name)
    assert not page.exception, page.exception


def test_connection_problems_are_readable(monkeypatch):
    def refuse(*args, **kwargs):
        raise httpx.ConnectError("[WinError 10061] refused")

    monkeypatch.setattr(api_client.client, "request", refuse)
    with pytest.raises(api_client.ApiError, match="Cannot reach the forecasting service"):
        api_client.get("/datasets")


def test_validation_errors_are_readable(monkeypatch):
    body = {"detail": [{"loc": ["body", "horizon"], "msg": "must be at least 1"}]}
    monkeypatch.setattr(
        api_client.client, "request", lambda *args, **kwargs: httpx.Response(422, json=body)
    )
    with pytest.raises(api_client.ApiError, match="horizon: must be at least 1"):
        api_client.get("/datasets")


def test_stock_table_conversion():
    frame = pd.DataFrame(
        {
            "stock_code": ["A", None],
            "current_stock": [5, None],
            "lead_time_days": [7, None],
            "safety_stock": [None, None],
        }
    )
    assert to_items(frame) == [{"stock_code": "A", "current_stock": 5, "lead_time_days": 7}]


def test_incomplete_stock_tables_are_explained():
    with pytest.raises(api_client.ApiError, match="needs these columns: lead_time_days"):
        to_items(pd.DataFrame({"stock_code": ["A"], "current_stock": [1]}))
    with pytest.raises(api_client.ApiError, match="Fill in current stock and lead time for: A"):
        to_items(
            pd.DataFrame({"stock_code": ["A"], "current_stock": [None], "lead_time_days": [7]})
        )
