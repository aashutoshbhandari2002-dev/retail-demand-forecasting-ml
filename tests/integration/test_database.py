from alembic import command
from sqlalchemy import func, select

from backend.app.db.models import Dataset, Product, Status, WeeklyDemand
from backend.app.db.repository import Repository
from backend.app.db.session import new_session
from tests.conftest import csv_bytes, upload
from tests.factories import row, transactions


def test_migrations_match_the_models(environment):
    command.check(environment)


def test_deleting_a_dataset_removes_its_rows(client):
    dataset_id = upload(client, csv_bytes(transactions(row()))).json()["id"]
    with new_session() as session:
        for table in (Product, WeeklyDemand):
            query = select(func.count()).where(table.dataset_id == dataset_id)
            assert session.scalar(query) == 1
        session.delete(session.get(Dataset, dataset_id))
        session.commit()
        for table in (Product, WeeklyDemand):
            query = select(func.count()).where(table.dataset_id == dataset_id)
            assert session.scalar(query) == 0


def test_interrupted_jobs_are_marked_as_failed(client):
    dataset_id = upload(client, csv_bytes(transactions(row()))).json()["id"]
    with new_session() as session:
        session.get(Dataset, dataset_id).status = Status.RUNNING
        session.commit()
        assert Repository(session).fail_interrupted() == 1
        session.commit()
    result = client.get(f"/datasets/{dataset_id}").json()
    assert result["status"] == "failed"
    assert "restarted" in result["error_message"]
