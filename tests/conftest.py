"""Shared fixtures.

API tests use SQLite by default, so they run anywhere. Set TEST_DATABASE_URL to run the
same tests against PostgreSQL. Both use the real Alembic migration.
"""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.app.db.session import get_engine
from backend.app.main import create_app
from tests.factories import history

ROOT = Path(__file__).resolve().parents[1]


def clear_caches() -> None:
    get_settings.cache_clear()
    get_engine.cache_clear()


@pytest.fixture(scope="session")
def environment(tmp_path_factory):
    folder = tmp_path_factory.mktemp("app")
    patch = pytest.MonkeyPatch()
    url = os.environ.get("TEST_DATABASE_URL", f"sqlite:///{folder / 'test.db'}")
    if not url.startswith("sqlite") and "test" not in url.rsplit("/", 1)[-1]:
        pytest.exit("TEST_DATABASE_URL must name a database containing 'test': tables are dropped.")
    patch.setenv("DATABASE_URL", url)
    patch.setenv("STORAGE_DIR", str(folder / "storage"))
    patch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{folder / 'mlflow.db'}")
    patch.setenv("MAX_UPLOAD_MB", "1")
    # MLflow writes artefacts to ./mlruns when its backend is a local file.
    patch.chdir(folder)
    clear_caches()
    config = Config()
    config.set_main_option("script_location", str(ROOT / "database" / "migrations"))
    command.upgrade(config, "head")
    yield config
    get_engine().dispose()
    command.downgrade(config, "base")
    patch.undo()
    clear_caches()


@pytest.fixture(scope="session")
def client(environment):
    with TestClient(create_app(), raise_server_exceptions=False) as test_client:
        yield test_client


def csv_bytes(frame) -> bytes:
    buffer = BytesIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue()


def upload(client, content: bytes, filename: str = "sales.csv", **data):
    return client.post("/datasets/upload", files={"file": (filename, content)}, data=data)


@pytest.fixture(scope="session")
def dataset(client) -> dict:
    """A processed dataset. TestClient finishes background jobs before returning."""
    response = upload(client, csv_bytes(history()), name="Synthetic test data")
    assert response.status_code == 202
    return client.get(f"/datasets/{response.json()['id']}").json()


@pytest.fixture(scope="session")
def experiment(client, dataset) -> dict:
    response = client.post("/experiments/train", json={"dataset_id": dataset["id"]})
    assert response.status_code == 202
    return client.get(f"/experiments/{response.json()['id']}").json()
