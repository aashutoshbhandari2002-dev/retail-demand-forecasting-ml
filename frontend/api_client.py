"""The dashboard's only route to data: HTTP calls to the API."""

from __future__ import annotations

import os
from typing import Any

import httpx

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
PAGE_SIZE = 500
# One shared client keeps connections open, which makes repeated calls much faster.
client = httpx.Client()


class ApiError(Exception):
    """A problem described in words a non-technical user can act on."""


def _message(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, list):  # Validation errors arrive as a list.
        return "; ".join(
            f"{' '.join(str(part) for part in item['loc'][1:])}: {item['msg']}".strip(": ")
            for item in detail
        )
    return detail or f"The server returned an unexpected response ({response.status_code})."


def request(method: str, path: str, **options: Any) -> Any:
    timeout = options.pop("timeout", 30)
    try:
        response = client.request(method, f"{API_URL}{path}", timeout=timeout, **options)
    except httpx.TimeoutException as error:
        raise ApiError("The server took too long to answer. Please try again.") from error
    except httpx.TransportError as error:
        raise ApiError("Cannot reach the forecasting service. Check that it is running.") from error
    if response.is_error:
        raise ApiError(_message(response))
    return response.json()


def get(path: str, **params: Any) -> Any:
    cleaned = {name: value for name, value in params.items() if value not in (None, "")}
    return request("GET", path, params=cleaned)


def get_all(path: str, **params: Any) -> list[dict]:
    """Follow pagination to the end."""
    items: list[dict] = []
    while True:
        page = get(path, limit=PAGE_SIZE, offset=len(items), **params)
        items += page["items"]
        if not page["items"] or len(items) >= page["total"]:
            return items


def upload(file, name: str) -> dict:
    return request(
        "POST",
        "/datasets/upload",
        files={"file": (file.name, file, "application/octet-stream")},
        data={"name": name},
        timeout=300,
    )
