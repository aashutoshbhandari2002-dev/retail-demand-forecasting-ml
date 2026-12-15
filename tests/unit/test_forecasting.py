import numpy as np
import pandas as pd
import pytest

from ml.forecasting.features import FEATURES, features_at, seasonal_value, training_table
from ml.forecasting.metrics import evaluate
from ml.forecasting.models import MODELS, create_model
from ml.forecasting.panel import (
    DemandPanel,
    EligibilityRules,
    Ineligible,
    build_panel,
    ineligibility,
)
from ml.forecasting.training import (
    TrainingConfig,
    TrainingError,
    chronological_splits,
    train_and_forecast,
)

START = pd.Timestamp("2010-01-04")
FAST = {"hist_gradient_boosting": {"max_iter": 10}, "xgboost": {"n_estimators": 10}}


def panel_of(values) -> DemandPanel:
    values = np.asarray(values, dtype=float)
    weeks = pd.date_range(START, periods=values.shape[1], freq="7D")
    codes = np.array([f"P{i}" for i in range(len(values))], dtype=object)
    return DemandPanel(codes, weeks, values)


def random_panel(products=6, weeks=80) -> DemandPanel:
    return panel_of(np.random.default_rng(1).poisson(20, size=(products, weeks)))


def test_panel_fills_zero_after_launch_and_nan_before():
    weekly = pd.DataFrame(
        {
            "stock_code": ["A", "A", "B"],
            "week_start": [START, START + pd.Timedelta(days=21), START + pd.Timedelta(days=14)],
            "demand_units": [5.0, 7.0, 3.0],
        }
    )
    panel = build_panel(weekly, START, START + pd.Timedelta(days=21))
    np.testing.assert_array_equal(panel.values, [[5, 0, 0, 7], [np.nan, np.nan, 3, 0]])


# --- Leakage ---------------------------------------------------------------------------


@pytest.mark.parametrize("origin", [30, 55, 70])
def test_features_do_not_change_when_the_future_changes(origin):
    """The most important test here: rewrite the future, and the features must not move."""
    panel = random_panel()
    altered = panel.values.copy()
    altered[:, origin + 1 :] = 1_000_000
    pd.testing.assert_frame_equal(
        features_at(panel, origin, range(1, 5)),
        features_at(panel_of(altered), origin, range(1, 5)),
    )


def test_training_table_ignores_everything_after_the_cutoff():
    panel = random_panel()
    altered = panel.values.copy()
    altered[:, 61:] = 1_000_000
    features, target = training_table(panel, 60, 4, 26)
    other_features, other_target = training_table(panel_of(altered), 60, 4, 26)
    pd.testing.assert_frame_equal(features, other_features)
    np.testing.assert_array_equal(target, other_target)
    assert (features["origin"] + features["horizon"]).max() == 60


def test_eligibility_uses_only_past_weeks():
    panel = random_panel()
    altered = panel.values.copy()
    altered[:, 51:] = 0
    rules = EligibilityRules()
    assert list(ineligibility(panel, 50, rules)) == list(
        ineligibility(panel_of(altered), 50, rules)
    )


def test_evaluation_periods_follow_training_and_do_not_overlap():
    splits = chronological_splits(104, TrainingConfig())
    origins = [split.origin for split in splits]
    assert origins == [87, 91, 95, 99]
    assert splits[-1].name == "test"
    assert origins[-1] + 4 == 103


def test_model_selection_ignores_the_test_period():
    """Make the test weeks unlike anything before them: the chosen model must not change."""
    panel = random_panel()
    altered = panel.values.copy()
    altered[:, -4:] = np.arange(6)[:, None] * 500.0
    config = TrainingConfig(models=("naive", "moving_average"))
    original = train_and_forecast(panel, config)
    changed = train_and_forecast(panel_of(altered), config)
    assert original.best_model == changed.best_model
    assert original.models[0].validation == changed.models[0].validation
    assert original.models[0].test != changed.models[0].test


# --- Feature values --------------------------------------------------------------------


def test_lags_rolling_means_and_season():
    panel = panel_of([np.arange(80)])
    row = features_at(panel, 60, [1, 4]).set_index("horizon")
    assert row.loc[1, "lag_1"] == 60
    assert row.loc[1, "lag_2"] == 59
    assert row.loc[1, "mean_4"] == np.mean([57, 58, 59, 60])
    assert row.loc[1, "same_week_last_year"] == 61 - 52
    assert row.loc[4, "same_week_last_year"] == 64 - 52
    assert row.loc[1, "weeks_since_sale"] == 0


def test_season_is_missing_without_a_year_of_history():
    panel = panel_of([np.arange(40)])
    assert np.isnan(seasonal_value(panel.values, 30, 1)).all()
    with pytest.raises(ValueError, match="longer than one season"):
        seasonal_value(panel.values, 30, 53)


def test_zero_demand_periods_give_finite_features():
    values = np.zeros((1, 60))
    values[0, 0] = 5
    row = features_at(panel_of(values), 50, [1]).iloc[0]
    assert row["zero_share_12"] == 1
    assert row["weeks_since_sale"] == 50
    assert np.isfinite(row["trend_4_over_12"])


# --- Eligibility -----------------------------------------------------------------------


def test_ineligibility_reasons():
    values = np.full((4, 60), 5.0)
    values[1, :50] = np.nan
    values[2, :] = 0
    values[2, ::10] = 1
    values[3, 40:] = 0
    reasons = ineligibility(panel_of(values), 59, EligibilityRules())
    assert list(reasons) == [
        None,
        Ineligible.SHORT_HISTORY,
        Ineligible.TOO_FEW_SALES_WEEKS,
        Ineligible.INACTIVE,
    ]


# --- Metrics ---------------------------------------------------------------------------


def test_metrics_by_hand():
    scores = evaluate([10, 0, 20], [12, 3, 15])
    assert scores["mae"] == pytest.approx(10 / 3)
    assert scores["rmse"] == pytest.approx(np.sqrt((4 + 9 + 25) / 3))
    assert scores["wape"] == pytest.approx(10 / 30)
    assert scores["bias"] == pytest.approx(0)


def test_percentages_are_undefined_when_nothing_sold():
    scores = evaluate([0, 0], [1, 2])
    assert scores["wape"] is None and scores["bias"] is None
    assert scores["mae"] == 1.5


@pytest.mark.parametrize(("actual", "forecast"), [([], []), ([1], [1, 2]), ([np.nan], [1])])
def test_invalid_metric_inputs(actual, forecast):
    with pytest.raises(ValueError):
        evaluate(actual, forecast)


# --- Models and training ---------------------------------------------------------------


def test_baseline_predictions():
    values = np.arange(80, dtype=float)
    rows = features_at(panel_of([values]), 60, [1])
    assert create_model("naive").predict(rows)[0] == 60
    assert create_model("seasonal_naive").predict(rows)[0] == 9
    assert create_model("moving_average").predict(rows)[0] == np.mean(values[53:61])


def test_seasonal_naive_falls_back_to_last_week():
    rows = features_at(panel_of([np.arange(40)]), 30, [1])
    assert create_model("seasonal_naive").predict(rows)[0] == 30


def test_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        create_model("crystal_ball")


@pytest.mark.parametrize("name", MODELS)
def test_models_are_reproducible_and_never_negative(name):
    panel = random_panel()
    features, target = training_table(panel, 60, 4, 26)
    rows = features_at(panel, 60, range(1, 5))
    first, second = (
        create_model(name, FAST.get(name)).fit(features, target).predict(rows) for _ in range(2)
    )
    np.testing.assert_array_equal(first, second)
    assert (first >= 0).all() and np.isfinite(first).all()


@pytest.mark.parametrize("name", ["hist_gradient_boosting", "xgboost"])
def test_tree_models_scale_with_the_size_of_the_product(name):
    """A product selling ten times as much should get a forecast of about ten times the size."""
    small = np.random.default_rng(3).poisson(50, size=(8, 80)).astype(float)
    panel = panel_of(np.vstack([small, small * 10]))
    features, target = training_table(panel, 75, 4, 26)
    model = create_model(name, {"min_samples_leaf": 20} if name.startswith("hist") else {})
    predicted = model.fit(features, target).predict(features_at(panel, 75, [1]))
    np.testing.assert_allclose(predicted[8:] / predicted[:8], 10, rtol=0.25)


def test_full_training_run():
    panel = random_panel()
    result = train_and_forecast(panel, TrainingConfig(params=FAST))
    assert {model.name for model in result.models} == set(MODELS)
    assert len(result.forecasts) == 6 * 4
    assert result.forecasts["week_start"].min() == panel.weeks[-1] + pd.Timedelta(days=7)
    best = min(result.models, key=lambda model: model.validation["rmse"])
    assert result.best_model == best.name


def test_stored_metrics_can_be_recomputed_from_backtest_rows():
    result = train_and_forecast(random_panel(), TrainingConfig(models=("naive",)))
    rows = result.backtest.query("split == 'test' and model == 'naive'")
    assert evaluate(rows["actual"], rows["predicted"])["wape"] == result.models[0].test["wape"]


def test_too_little_history_is_explained():
    with pytest.raises(TrainingError, match="at least 46 complete weeks.*has 30"):
        train_and_forecast(random_panel(weeks=30), TrainingConfig())


def test_no_eligible_products_is_explained():
    values = np.zeros((2, 80))
    values[:, 0] = 1
    with pytest.raises(TrainingError, match="No product had enough sales history"):
        train_and_forecast(panel_of(values), TrainingConfig(models=("naive",)))


def test_feature_columns_match_declaration():
    assert list(features_at(random_panel(), 50, [1]).columns[2:]) == FEATURES
