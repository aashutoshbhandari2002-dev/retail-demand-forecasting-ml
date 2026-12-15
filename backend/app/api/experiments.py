from fastapi import APIRouter, BackgroundTasks, status

from backend.app.api.dependencies import Limit, Offset, RepositoryDep, SettingsDep
from backend.app.core.errors import NotFound
from backend.app.schemas import (
    ExperimentOut,
    ForecastOut,
    HoldoutPredictionOut,
    IneligibleOut,
    Page,
    TrainRequest,
)
from backend.app.services import experiments as service

router = APIRouter()


@router.post(
    "/experiments/train",
    status_code=status.HTTP_202_ACCEPTED,
    tags=["experiments"],
    summary="Train and compare models",
)
def train(
    request: TrainRequest,
    repository: RepositoryDep,
    settings: SettingsDep,
    background: BackgroundTasks,
) -> ExperimentOut:
    """Returns immediately. Poll `GET /experiments/{id}` until it is `ready` or `failed`."""
    experiment = service.create_experiment(repository, request)
    background.add_task(service.run_experiment, experiment.id, request.models, settings)
    return ExperimentOut.model_validate(experiment)


@router.get("/experiments", tags=["experiments"], summary="List experiments, newest first")
def list_experiments(
    repository: RepositoryDep,
    dataset_id: str | None = None,
    limit: Limit = 50,
    offset: Offset = 0,
) -> Page[ExperimentOut]:
    items, total = repository.experiments(dataset_id, limit, offset)
    rows = [ExperimentOut.model_validate(item) for item in items]
    return Page(items=rows, total=total, limit=limit, offset=offset)


@router.get("/experiments/{experiment_id}", tags=["experiments"], summary="Get one experiment")
def get_experiment(repository: RepositoryDep, experiment_id: str) -> ExperimentOut:
    return ExperimentOut.model_validate(service.get_experiment(repository, experiment_id))


@router.get(
    "/experiments/{experiment_id}/ineligible-products",
    tags=["experiments"],
    summary="Products that were not forecast, and why",
)
def ineligible_products(
    repository: RepositoryDep, experiment_id: str, limit: Limit = 50, offset: Offset = 0
) -> Page[IneligibleOut]:
    service.get_finished_experiment(repository, experiment_id)
    items, total = repository.ineligible(experiment_id, limit, offset)
    rows = [IneligibleOut.model_validate(item) for item in items]
    return Page(items=rows, total=total, limit=limit, offset=offset)


@router.get(
    "/experiments/{experiment_id}/holdout-predictions/{stock_code}",
    tags=["experiments"],
    summary="Every model's test-period predictions for one product",
)
def holdout_predictions(
    repository: RepositoryDep, experiment_id: str, stock_code: str
) -> list[HoldoutPredictionOut]:
    service.get_finished_experiment(repository, experiment_id)
    rows = repository.holdout_predictions(experiment_id, stock_code.upper())
    return [HoldoutPredictionOut.model_validate(row) for row in rows]


@router.get("/forecasts/{experiment_id}", tags=["forecasts"], summary="Future demand forecasts")
def forecasts(
    repository: RepositoryDep,
    experiment_id: str,
    stock_code: str | None = None,
    limit: Limit = 100,
    offset: Offset = 0,
) -> Page[ForecastOut]:
    service.get_finished_experiment(repository, experiment_id)
    code = stock_code.strip().upper() if stock_code else None
    items, total = repository.forecasts(experiment_id, code, limit, offset)
    if code and not total:
        excluded = repository.ineligible_product(experiment_id, code)
        raise NotFound(
            f"No forecast for {code}. {excluded.explanation}"
            if excluded
            else f"Product {code} does not appear in the training data."
        )
    rows = [ForecastOut.model_validate(item) for item in items]
    return Page(items=rows, total=total, limit=limit, offset=offset)
