import pytest

from ml.forecasting.inventory import StockInput, demand_over, recommend


def test_worked_example():
    stock = StockInput(current_stock=50, lead_time_days=14, safety_stock=20)
    result = recommend([70, 70, 70, 70], weekly_std=10, stock=stock)
    assert result.lead_time_demand == 140
    assert result.reorder_point == 160
    assert result.order_up_to_level == 230
    assert result.reorder_now and result.suggested_order == 180


def test_calculated_safety_stock():
    stock = StockInput(current_stock=0, lead_time_days=28, service_level=0.95)
    result = recommend([10] * 4, weekly_std=10, stock=stock)
    assert result.safety_stock == pytest.approx(1.6449 * 10 * 2, abs=0.01)
    assert result.safety_stock_source == "calculated"


def test_enough_stock_means_no_order():
    result = recommend([10] * 4, 1, StockInput(current_stock=500, lead_time_days=7))
    assert not result.reorder_now and result.suggested_order == 0


def test_units_on_order_count_towards_the_position():
    result = recommend([10] * 4, 0, StockInput(current_stock=0, on_order=500, lead_time_days=7))
    assert result.stock_position == 500 and not result.reorder_now


def test_demand_is_prorated_and_extrapolated():
    assert demand_over([7, 14], 3.5) == 3.5
    assert demand_over([7, 14], 10.5) == 14
    assert demand_over([10, 20], 28) == 60
    long_lead = recommend([10, 20], 0, StockInput(current_stock=0, lead_time_days=28))
    assert long_lead.extrapolated


def test_zero_forecast_has_no_cover_figure():
    result = recommend([0, 0], 0, StockInput(current_stock=5, lead_time_days=7))
    assert result.weeks_of_cover is None and result.suggested_order == 0


@pytest.mark.parametrize(
    "values",
    [
        {"current_stock": -1, "lead_time_days": 7},
        {"current_stock": 1, "lead_time_days": -7},
        {"current_stock": 1, "lead_time_days": 7, "service_level": 1.0},
        {"current_stock": 1, "lead_time_days": 7, "safety_stock": -1},
        {"current_stock": 1, "lead_time_days": 7, "review_period_days": 0},
    ],
)
def test_impossible_inputs_are_rejected(values):
    with pytest.raises(ValueError):
        StockInput(**values)
