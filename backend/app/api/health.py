from fastapi import APIRouter

from backend.app.api.dependencies import RepositoryDep
from backend.app.schemas import Health

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live", summary="Is the process running?")
def live() -> Health:
    return Health(status="ok")


@router.get("/ready", summary="Can the API reach its database?")
def ready(repository: RepositoryDep) -> Health:
    repository.ping()
    return Health(status="ok")
