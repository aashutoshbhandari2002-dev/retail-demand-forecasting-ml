"""Application errors and the handlers that turn them into safe JSON responses."""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)


class AppError(Exception):
    """An expected problem, with a message that is safe to show to the user."""

    status_code = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidInput(AppError):
    status_code = 422


class NotFound(AppError):
    status_code = 404


class Conflict(AppError):
    status_code = 409


class FileTooLarge(AppError):
    status_code = 413


class UnsupportedFile(AppError):
    status_code = 415


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def expected(_: Request, error: AppError) -> JSONResponse:
        return JSONResponse({"detail": error.message}, status_code=error.status_code)

    @app.exception_handler(SQLAlchemyError)
    async def database(request: Request, error: SQLAlchemyError) -> JSONResponse:
        logger.error("Database error on %s", request.url.path, exc_info=error)
        return JSONResponse({"detail": "The database is unavailable."}, status_code=503)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, error: Exception) -> JSONResponse:
        # Details go to the log. The client never sees a stack trace.
        logger.error("Unhandled error on %s", request.url.path, exc_info=error)
        return JSONResponse({"detail": "Something went wrong on the server."}, status_code=500)
