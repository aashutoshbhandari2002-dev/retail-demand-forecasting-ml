"""Store uploads and process them into weekly demand."""

from __future__ import annotations

import hashlib
import logging
import shutil
from pathlib import Path, PurePath
from typing import BinaryIO

from backend.app.core.config import Settings
from backend.app.core.errors import Conflict, FileTooLarge, InvalidInput, NotFound, UnsupportedFile
from backend.app.db.models import Dataset, Product, Status, WeeklyDemand, new_id, now
from backend.app.db.repository import Repository
from backend.app.db.session import new_session
from backend.app.services.jobs import heavy_job
from ml.data.aggregation import complete_week_range, product_summary, weekly_demand
from ml.data.cleaning import clean_transactions
from ml.data.loading import SUPPORTED_EXTENSIONS, DatasetError, load_transactions
from ml.data.profiling import exploratory_summary, quality_report
from ml.data.schema import INVOICE_DATE

logger = logging.getLogger(__name__)
MEGABYTE = 1 << 20


def dataset_folder(settings: Settings, dataset_id: str) -> Path:
    return settings.storage_dir / "datasets" / dataset_id


def _save(source: BinaryIO, target: Path, limit_mb: int) -> tuple[int, str]:
    """Stream to disk, so a large upload is never held in memory."""
    size, digest = 0, hashlib.sha256()
    with target.open("wb") as output:
        while chunk := source.read(MEGABYTE):
            size += len(chunk)
            if size > limit_mb * MEGABYTE:
                raise FileTooLarge(f"The file is larger than the {limit_mb} MB limit.")
            digest.update(chunk)
            output.write(chunk)
    return size, digest.hexdigest()


def _check_content(path: Path, extension: str) -> None:
    """An extension is only a claim, so check that the content agrees with it."""
    with path.open("rb") as handle:
        start = handle.read(4096)
    is_zip = start.startswith(b"PK\x03\x04")
    if (extension == ".xlsx") != is_zip or (extension == ".csv" and b"\x00" in start):
        raise UnsupportedFile(f"The file content does not look like a {extension} file.")


def create_dataset(
    repository: Repository, settings: Settings, source: BinaryIO, filename: str, name: str
) -> Dataset:
    # Any folder part is dropped, so a crafted filename cannot escape the upload folder.
    original = PurePath(filename.replace("\\", "/")).name[-255:]
    extension = PurePath(original).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFile("Upload a CSV or XLSX file.")

    dataset_id = new_id()
    folder = dataset_folder(settings, dataset_id)
    folder.mkdir(parents=True)
    stored = folder / f"original{extension}"
    try:
        size, digest = _save(source, stored, settings.max_upload_mb)
        if size == 0:
            raise InvalidInput("The file is empty.")
        _check_content(stored, extension)
        dataset = Dataset(
            id=dataset_id,
            name=name.strip()[:200] or PurePath(original).stem[:200],
            original_filename=original,
            stored_filename=stored.name,
            size_bytes=size,
            sha256=digest,
            status=Status.QUEUED,
        )
        repository.session.add(dataset)
        repository.session.commit()
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return dataset


def process_dataset(dataset_id: str, settings: Settings) -> None:
    """Background job: load, label, profile, aggregate and store."""
    with heavy_job, new_session() as session:
        repository = Repository(session)
        dataset = repository.dataset(dataset_id)
        dataset.status = Status.RUNNING
        session.commit()
        folder = dataset_folder(settings, dataset_id)
        try:
            clean = clean_transactions(load_transactions(folder / dataset.stored_filename))
            # Every labelled row is kept, beside the untouched original.
            clean.to_parquet(folder / "labelled.parquet", index=False)
            weekly = weekly_demand(clean)
            weeks = complete_week_range(clean[INVOICE_DATE])

            dataset.quality = quality_report(clean)
            dataset.exploration = exploratory_summary(clean, weekly)
            dataset.row_count = len(clean)
            if weeks:
                dataset.first_week, dataset.last_week = (week.date() for week in weeks)
            products = product_summary(clean, weekly).astype({"description": object})
            products["description"] = products["description"].where(
                products["description"].notna(), None
            )
            repository.bulk_insert(Product, products, dataset_id=dataset_id)
            repository.bulk_insert(WeeklyDemand, weekly, dataset_id=dataset_id)
            dataset.status, dataset.finished_at = Status.READY, now()
            session.commit()
        except Exception as error:
            session.rollback()
            logger.exception("Processing dataset %s failed", dataset_id)
            dataset = repository.dataset(dataset_id)
            dataset.status, dataset.finished_at = Status.FAILED, now()
            dataset.error_message = (
                str(error)
                if isinstance(error, DatasetError)
                else "The file could not be processed. See the server log for details."
            )
            session.commit()


def get_dataset(repository: Repository, dataset_id: str) -> Dataset:
    dataset = repository.dataset(dataset_id)
    if dataset is None:
        raise NotFound("Dataset not found.")
    return dataset


def get_ready_dataset(repository: Repository, dataset_id: str) -> Dataset:
    dataset = get_dataset(repository, dataset_id)
    if dataset.status == Status.FAILED:
        raise Conflict(f"This dataset could not be processed: {dataset.error_message}")
    if dataset.status != Status.READY:
        raise Conflict("This dataset is still being processed.")
    return dataset
