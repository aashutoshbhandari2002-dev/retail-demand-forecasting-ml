"""Record experiments in MLflow."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import joblib
import mlflow

from ml.forecasting.features import FEATURES
from ml.forecasting.training import TrainingResult

logger = logging.getLogger(__name__)
METRICS = ("mae", "rmse", "wape", "bias")


def _metrics(result) -> dict[str, float]:
    values = {f"validation_{m}": result.validation[m] for m in METRICS}
    values |= {f"test_{m}": result.test[m] for m in METRICS}
    values["fit_seconds"] = result.fit_seconds
    return {name: value for name, value in values.items() if value is not None}


def log_experiment(
    result: TrainingResult,
    *,
    tracking_uri: str,
    experiment_name: str,
    run_name: str,
    dataset_id: str,
) -> tuple[str, dict[str, str], str]:
    """One parent run per experiment and one child run per model.

    Returns the parent run id, the child run id of each model and the URI of the artefact.
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    children: dict[str, str] = {}
    with mlflow.start_run(run_name=run_name) as parent:
        mlflow.set_tags({"dataset_id": dataset_id, "best_model": result.best_model})
        mlflow.log_params(
            {
                "horizon": result.config.horizon,
                "validation_folds": result.config.validation_folds,
                **result.summary["rules"],
                **result.periods,
            }
        )
        mlflow.log_metrics(
            {
                "products_forecast": result.summary["products_forecast"],
                "training_examples": result.summary["training_examples"],
            }
        )
        for model in result.models:
            with mlflow.start_run(run_name=model.name, nested=True) as child:
                children[model.name] = child.info.run_id
                mlflow.set_tags(
                    {
                        "dataset_id": dataset_id,
                        "model": model.name,
                        "is_baseline": model.is_baseline,
                        "selected": model.name == result.best_model,
                    }
                )
                mlflow.log_params(model.params)
                mlflow.log_metrics(_metrics(model))
                for step, fold in enumerate(model.folds, start=1):
                    mlflow.log_metrics(
                        {f"fold_{m}": fold[m] for m in METRICS if fold[m] is not None}, step=step
                    )
        mlflow.log_dict({"features": FEATURES}, "features.json")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            joblib.dump(result.final_model, path)
            mlflow.log_artifact(str(path), "model")
        return parent.info.run_id, children, f"runs:/{parent.info.run_id}/model/model.joblib"
