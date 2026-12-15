"""FastAPI application."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.api import datasets, experiments, health, inventory
from backend.app.core.config import get_settings
from backend.app.core.errors import register_error_handlers
from backend.app.db.repository import Repository
from backend.app.db.session import new_session

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    with new_session() as session:
        interrupted = Repository(session).fail_interrupted()
        session.commit()
    if interrupted:
        logger.warning("Marked %s interrupted job(s) as failed", interrupted)
    yield


def create_app() -> FastAPI:
    logging.basicConfig(
        level=get_settings().log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app = FastAPI(
        title="Retail Demand Forecasting API",
        version="0.1.0",
        description="Upload transactions, compare forecasting models and plan replenishment.",
        lifespan=lifespan,
    )
    register_error_handlers(app)
    for module in (health, datasets, experiments, inventory):
        app.include_router(module.router)
    return app


app = create_app()
