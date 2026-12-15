from typing import Annotated, Literal

from fastapi import APIRouter, BackgroundTasks, File, Form, UploadFile, status

from backend.app.api.dependencies import Limit, Offset, RepositoryDep, SettingsDep
from backend.app.core.errors import NotFound
from backend.app.schemas import (
    DatasetOut,
    DatasetProfile,
    Page,
    ProductHistory,
    ProductOut,
    WeekOut,
)
from backend.app.services import datasets as service

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.post(
    "/upload",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a CSV or XLSX transaction file",
)
def upload(
    repository: RepositoryDep,
    settings: SettingsDep,
    background: BackgroundTasks,
    file: Annotated[UploadFile, File()],
    name: Annotated[str, Form(max_length=200)] = "",
) -> DatasetOut:
    """Returns immediately. Poll `GET /datasets/{id}` until `status` is `ready` or `failed`."""
    dataset = service.create_dataset(repository, settings, file.file, file.filename or "", name)
    background.add_task(service.process_dataset, dataset.id, settings)
    return DatasetOut.model_validate(dataset)


@router.get("", summary="List datasets, newest first")
def list_datasets(
    repository: RepositoryDep, limit: Limit = 50, offset: Offset = 0
) -> Page[DatasetOut]:
    items, total = repository.datasets(limit, offset)
    rows = [DatasetOut.model_validate(item) for item in items]
    return Page(items=rows, total=total, limit=limit, offset=offset)


@router.get("/{dataset_id}", summary="Get one dataset")
def get_dataset(repository: RepositoryDep, dataset_id: str) -> DatasetOut:
    return DatasetOut.model_validate(service.get_dataset(repository, dataset_id))


@router.get("/{dataset_id}/profile", summary="Data quality report and exploratory summary")
def get_profile(repository: RepositoryDep, dataset_id: str) -> DatasetProfile:
    dataset = service.get_ready_dataset(repository, dataset_id)
    return DatasetProfile(
        dataset_id=dataset.id, quality=dataset.quality, exploration=dataset.exploration
    )


@router.get("/{dataset_id}/products", summary="Search and rank products")
def list_products(
    repository: RepositoryDep,
    dataset_id: str,
    search: str | None = None,
    sort: Literal["revenue", "demand_units", "returned_units", "order_count"] = "revenue",
    limit: Limit = 50,
    offset: Offset = 0,
) -> Page[ProductOut]:
    service.get_ready_dataset(repository, dataset_id)
    items, total = repository.products(dataset_id, search, sort, limit, offset)
    rows = [ProductOut.model_validate(item) for item in items]
    return Page(items=rows, total=total, limit=limit, offset=offset)


@router.get("/{dataset_id}/products/{stock_code}/history", summary="Weekly history of one product")
def product_history(repository: RepositoryDep, dataset_id: str, stock_code: str) -> ProductHistory:
    """Weeks without any sales or returns are not listed."""
    service.get_ready_dataset(repository, dataset_id)
    product = repository.product(dataset_id, stock_code.upper())
    if product is None:
        raise NotFound("Product not found in this dataset.")
    weeks = repository.product_history(dataset_id, product.stock_code)
    return ProductHistory(
        product=ProductOut.model_validate(product),
        weeks=[WeekOut.model_validate(week) for week in weeks],
    )
