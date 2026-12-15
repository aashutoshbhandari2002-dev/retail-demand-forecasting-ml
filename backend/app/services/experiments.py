"""Create experiments, run training and store results."""

from __future__ import annotations

import logging

import pandas as pd

from backend.app.core.config import Settings
from backend.app.core.errors import Conflict, InvalidInput, NotFound
from backend.app.db.models import (
    Experiment,
    Forecast,
    HoldoutPrediction,
    IneligibleProduct,
    ModelRun,
    Status,
    now,
)
from backend.app.db.repository import Repository
from backend.app.db.session import new_session
from backend.app.schemas import TrainRequest
from backend.app.services.datasets import get_ready_dataset
from backend.app.services.jobs import heavy_job
from ml.forecasting.panel import build_panel
from ml.forecasting.tracking import METRICS, log_experiment
from ml.forecasting.training import (
    TrainingConfig,
    TrainingError,
    TrainingResult,
    train_and_forecast,
)

logger = logging.getLogger(__name__)


def create_experiment(repository: Repository, request: TrainRequest) -> Experiment:
    dataset = get_ready_dataset(repository, request.dataset_id)
    if dataset.first_week is None:
        raise InvalidInput("This dataset does not contain a complete week of sales.")
    experiment = Experiment(
        dataset_id=dataset.id,
        name=request.name or f"{dataset.name[:170]} {now():%Y-%m-%d %H:%M}",
        horizon=request.horizon,
        validation_folds=request.validation_folds,
        model_runs=[],
    )
    repository.session.add(experiment)
    repository.session.commit()
    return experiment


def _store(repository: Repository, experiment: Experiment, result: TrainingResult) -> None:
    experiment.best_model = result.best_model
    experiment.periods = result.periods
    experiment.summary = result.summary
    experiment.model_runs = [
        ModelRun(
            model_name=model.name,
            label=model.label,
            is_baseline=model.is_baseline,
            params=model.params,
            folds=model.folds,
            fit_seconds=model.fit_seconds,
            **{f"validation_{metric}": model.validation[metric] for metric in METRICS},
            **{f"test_{metric}": model.test[metric] for metric in METRICS},
        )
        for model in result.models
    ]
    repository.session.flush()
    holdout = result.backtest[result.backtest["split"] == "test"]
    holdout = holdout.rename(columns={"model": "model_name"}).drop(columns=["split", "horizon"])
    repository.bulk_insert(Forecast, result.forecasts, experiment_id=experiment.id)
    repository.bulk_insert(IneligibleProduct, result.ineligible, experiment_id=experiment.id)
    repository.bulk_insert(HoldoutPrediction, holdout, experiment_id=experiment.id)


def _track(experiment: Experiment, result: TrainingResult, settings: Settings) -> None:
    """MLflow is a record of the work, so losing it must not lose the results."""
    try:
        run_id, children, uri = log_experiment(
            result,
            tracking_uri=settings.mlflow_tracking_uri,
            experiment_name=settings.mlflow_experiment,
            run_name=experiment.name,
            dataset_id=experiment.dataset_id,
        )
    except Exception:
        logger.exception("MLflow tracking failed for experiment %s", experiment.id)
        return
    experiment.mlflow_run_id, experiment.artifact_uri = run_id, uri
    for model_run in experiment.model_runs:
        model_run.mlflow_run_id = children.get(model_run.model_name)


def run_experiment(experiment_id: str, models: list[str], settings: Settings) -> None:
    """Background job: train, store and track."""
    with heavy_job, new_session() as session:
        repository = Repository(session)
        experiment = repository.experiment(experiment_id)
        dataset = repository.dataset(experiment.dataset_id)

        def progress(message: str) -> None:
            experiment.progress = message
            session.commit()

        experiment.status = Status.RUNNING
        progress("Loading weekly demand")
        try:
            panel = build_panel(
                repository.weekly_frame(dataset.id),
                pd.Timestamp(dataset.first_week),
                pd.Timestamp(dataset.last_week),
            )
            config = TrainingConfig(
                horizon=experiment.horizon,
                validation_folds=experiment.validation_folds,
                models=tuple(models),
            )
            result = train_and_forecast(panel, config, progress)
            progress("Saving results")
            _store(repository, experiment, result)
            _track(experiment, result, settings)
            experiment.status, experiment.progress = Status.READY, None
            experiment.finished_at = now()
            session.commit()
        except Exception as error:
            session.rollback()
            logger.exception("Experiment %s failed", experiment_id)
            experiment = repository.experiment(experiment_id)
            experiment.status, experiment.progress = Status.FAILED, None
            experiment.finished_at = now()
            experiment.error_message = (
                str(error)
                if isinstance(error, TrainingError)
                else "Training failed. See the server log for details."
            )
            session.commit()


def get_experiment(repository: Repository, experiment_id: str) -> Experiment:
    experiment = repository.experiment(experiment_id)
    if experiment is None:
        raise NotFound("Experiment not found.")
    return experiment


def get_finished_experiment(repository: Repository, experiment_id: str) -> Experiment:
    experiment = get_experiment(repository, experiment_id)
    if experiment.status == Status.FAILED:
        raise Conflict(f"This experiment failed: {experiment.error_message}")
    if experiment.status != Status.READY:
        raise Conflict("This experiment has not finished yet.")
    return experiment
