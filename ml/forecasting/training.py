"""Backtest every model, pick one on validation data, test it once, then forecast."""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ml.forecasting.features import features_at, training_table
from ml.forecasting.metrics import evaluate
from ml.forecasting.models import MODELS, ForecastModel, create_model
from ml.forecasting.panel import DemandPanel, EligibilityRules, ineligibility

logger = logging.getLogger(__name__)


class TrainingError(ValueError):
    """Training cannot proceed. The message is written for the person who started it."""


@dataclass(frozen=True)
class TrainingConfig:
    horizon: int = 4
    validation_folds: int = 3
    models: tuple[str, ...] = tuple(MODELS)
    params: dict[str, dict[str, Any]] = field(default_factory=dict)
    rules: EligibilityRules = EligibilityRules()


@dataclass
class Split:
    """Train on targets up to ``origin``; evaluate on the ``horizon`` weeks after it."""

    name: str
    origin: int


@dataclass
class ModelResult:
    name: str
    label: str
    is_baseline: bool
    params: dict[str, Any]
    folds: list[dict[str, Any]]
    validation: dict[str, float | None]
    test: dict[str, Any]
    fit_seconds: float


@dataclass
class TrainingResult:
    config: TrainingConfig
    best_model: str
    models: list[ModelResult]
    periods: dict[str, Any]
    backtest: pd.DataFrame
    forecasts: pd.DataFrame
    ineligible: pd.DataFrame
    final_model: ForecastModel
    summary: dict[str, Any]


def chronological_splits(week_count: int, config: TrainingConfig) -> list[Split]:
    """Rolling-origin validation folds followed by one final holdout, oldest first.

    Evaluation windows do not overlap, and every window lies after its training data.
    """
    last = week_count - 1
    test = Split("test", last - config.horizon)
    folds = [
        Split(f"validation_{config.validation_folds - i + 1}", test.origin - i * config.horizon)
        for i in range(config.validation_folds, 0, -1)
    ]
    # The earliest fold needs a full eligibility window plus targets to learn from.
    required = config.rules.min_history_weeks + config.horizon
    if folds[0].origin + 1 < required:
        needed = required + config.horizon * (config.validation_folds + 1)
        raise TrainingError(
            f"Training needs at least {needed} complete weeks of data for these settings, "
            f"but this dataset has {week_count}. Use a longer history or fewer validation folds."
        )
    return [*folds, test]


def _evaluation_rows(panel: DemandPanel, origin: int, config: TrainingConfig) -> pd.DataFrame:
    eligible = np.flatnonzero(pd.isna(ineligibility(panel, origin, config.rules)))
    if not len(eligible):
        raise TrainingError(
            f"No product had enough sales history by {panel.weeks[origin].date()} to be forecast. "
            f"Each needs {config.rules.min_history_weeks} weeks of history and sales in "
            f"{config.rules.min_sales_weeks} of them."
        )
    rows = features_at(panel, origin, range(1, config.horizon + 1))
    return rows[rows["product"].isin(eligible)].reset_index(drop=True)


def _week(panel: DemandPanel, index: int) -> str:
    return panel.weeks[index].date().isoformat()


def _average(folds: list[dict[str, Any]]) -> dict[str, float | None]:
    averaged = {}
    for metric in ("mae", "rmse", "wape", "bias"):
        values = [fold[metric] for fold in folds if fold[metric] is not None]
        averaged[metric] = float(np.mean(values)) if values else None
    return averaged


def train_and_forecast(
    panel: DemandPanel,
    config: TrainingConfig,
    progress: Callable[[str], None] = lambda message: None,
) -> TrainingResult:
    splits = chronological_splits(len(panel.weeks), config)
    scores: dict[str, dict[str, dict]] = {name: {} for name in config.models}
    seconds = dict.fromkeys(config.models, 0.0)
    backtest_parts = []

    for number, split in enumerate(splits, start=1):
        progress(f"Evaluating period {number} of {len(splits)}")
        features, target = training_table(
            panel, split.origin, config.horizon, config.rules.min_history_weeks
        )
        rows = _evaluation_rows(panel, split.origin, config)
        target_index = (rows["origin"] + rows["horizon"]).to_numpy(dtype=int)
        actual = panel.values[rows["product"].to_numpy(), target_index]
        period = {
            "train_end": _week(panel, split.origin),
            "start": _week(panel, split.origin + 1),
            "end": _week(panel, split.origin + config.horizon),
            "products": int(rows["product"].nunique()),
        }
        for name in config.models:
            started = time.perf_counter()
            model = create_model(name, config.params.get(name)).fit(features, target)
            seconds[name] += time.perf_counter() - started
            predicted = model.predict(rows)
            scores[name][split.name] = {**period, **evaluate(actual, predicted)}
            backtest_parts.append(
                pd.DataFrame(
                    {
                        "stock_code": panel.products[rows["product"]],
                        "model": name,
                        "split": split.name,
                        "week_start": panel.weeks[target_index],
                        "horizon": rows["horizon"].astype(int),
                        "actual": actual,
                        "predicted": predicted,
                    }
                )
            )
            logger.info("%s %s WAPE=%s", split.name, name, scores[name][split.name]["wape"])

    fold_names = [split.name for split in splits[:-1]]
    results = [
        ModelResult(
            name=name,
            label=MODELS[name].label,
            is_baseline=MODELS[name].is_baseline,
            params=create_model(name, config.params.get(name)).params,
            folds=[{"fold": fold, **scores[name][fold]} for fold in fold_names],
            validation=_average([scores[name][fold] for fold in fold_names]),
            test=scores[name]["test"],
            fit_seconds=round(seconds[name], 2),
        )
        for name in config.models
    ]
    # Selection reads validation scores only. Choosing on the test period would make the
    # reported test error optimistic. RMSE is lowest for a forecast of average demand, while
    # WAPE is lowest for the median and so rewards under-forecasting skewed demand.
    best = min(results, key=lambda result: result.validation["rmse"])

    progress(f"Refitting {best.label} on all weeks and forecasting")
    last = len(panel.weeks) - 1
    features, target = training_table(panel, last, config.horizon, config.rules.min_history_weeks)
    final_model = create_model(best.name, config.params.get(best.name)).fit(features, target)
    rows = _evaluation_rows(panel, last, config)
    forecasts = pd.DataFrame(
        {
            "stock_code": panel.products[rows["product"]],
            "week_start": panel.weeks[last] + pd.to_timedelta(rows["horizon"] * 7, unit="D"),
            "horizon": rows["horizon"].astype(int),
            "forecast_units": final_model.predict(rows),
            "recent_weekly_std": rows["std_26"].to_numpy(),
        }
    )

    reasons = ineligibility(panel, last, config.rules)
    excluded = ~pd.isna(reasons)
    ineligible = pd.DataFrame(
        {
            "stock_code": panel.products[excluded],
            "reason": [reason.value for reason in reasons[excluded]],
            "explanation": [config.rules.explain(reason) for reason in reasons[excluded]],
        }
    )
    return TrainingResult(
        config=config,
        best_model=best.name,
        models=results,
        periods={
            "data_start": _week(panel, 0),
            "data_end": _week(panel, last),
            "validation_start": results[0].folds[0]["start"],
            "validation_end": results[0].folds[-1]["end"],
            "test_start": results[0].test["start"],
            "test_end": results[0].test["end"],
            "forecast_start": forecasts["week_start"].min().date().isoformat(),
            "forecast_end": forecasts["week_start"].max().date().isoformat(),
        },
        backtest=pd.concat(backtest_parts, ignore_index=True),
        forecasts=forecasts,
        ineligible=ineligible,
        final_model=final_model,
        summary={
            "products_total": int(len(panel.products)),
            "products_forecast": int(forecasts["stock_code"].nunique()),
            "products_ineligible": dict(Counter(ineligible["reason"])),
            "training_examples": int(len(features)),
            "rules": asdict(config.rules),
        },
    )
