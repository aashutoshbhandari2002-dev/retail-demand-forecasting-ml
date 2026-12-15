# Machine-learning methodology

## Task

Predict `demand_units` for each product in each of the next four weeks (1 to 12 can be chosen). See the
[data dictionary](DATA_DICTIONARY.md) for how demand is defined.

Weeks after a product's first sale with no sales are zero. Weeks before its first sale are missing,
because there was no demand to observe.

## Which products are forecast

Checked again at every forecast origin, using only weeks known at that point:

| Rule | Default | Reason shown to the user |
|---|---|---|
| Weeks since first sale | at least 26 | `short_history` |
| Weeks with sales | at least 12 | `too_few_sales_weeks` |
| Sold in the last | 12 weeks | `inactive` |

## Features

An example is (product, origin, horizon). Features use demand up to and including the origin week, or the
calendar of the target week.

| Feature | Known at prediction time because |
|---|---|
| `lag_1, 2, 3, 4, 8, 12` | They are completed weeks. `lag_1` is the origin week itself |
| `mean_*`, `std_*` over 4, 8, 12, 26 weeks | Each window ends at the origin |
| `zero_share_12`, `trend_4_over_12`, `lifetime_mean` | Same |
| `weeks_since_launch`, `weeks_since_sale` | Same |
| `same_week_last_year` | 52 weeks before the target, always at or before the origin |
| `season_mean_last_year` | Average around that week, cut off at the origin |
| `horizon` | Chosen by us |
| `target_week_of_year`, `target_month`, `target_weeks_to_christmas` | Calendar dates are known ahead |

## Models

| Model | Type | Forecast |
|---|---|---|
| Naive | Baseline | Last completed week |
| Seasonal naive | Baseline | Same week last year, or last week if there is none |
| Moving average | Baseline | Mean of the last 8 weeks |
| Histogram gradient boosting | scikit-learn | 300 trees, Poisson loss |
| XGBoost | XGBoost | 300 trees, Poisson loss |

The two ML models predict demand relative to the product's 26-week mean, weighted by that mean. No
preprocessing statistics are fitted on the dataset as a whole. The random seed is 42. Hyperparameters are
sensible fixed values and were not searched extensively.

## Validation

```mermaid
gantt
    dateFormat YYYY-MM-DD
    axisFormat %b %Y
    section Validation 1
    Train    :a1, 2009-12-07, 2011-08-15
    Evaluate :crit, a2, 2011-08-15, 2011-09-12
    section Validation 2
    Train    :b1, 2009-12-07, 2011-09-12
    Evaluate :crit, b2, 2011-09-12, 2011-10-10
    section Validation 3
    Train    :c1, 2009-12-07, 2011-10-10
    Evaluate :crit, c2, 2011-10-10, 2011-11-07
    section Test
    Train    :d1, 2009-12-07, 2011-11-07
    Evaluate :crit, d2, 2011-11-07, 2011-12-05
```

1. Train every model on each validation period's past and evaluate on the four weeks after it.
2. Choose the model with the lowest average validation RMSE.
3. Report every model on the test period, which plays no part in step 2.
4. Retrain the chosen model on all weeks and forecast the next four.

The forecast therefore comes from a model trained on slightly more data than the one that was tested.

## Metrics

With error = forecast − actual:

| Metric | Formula | Use |
|---|---|---|
| RMSE | √mean(error²) | Chooses the model |
| MAE | mean(abs(error)) | Typical miss in units |
| WAPE | sum(abs(error)) / sum(actual) | Share of demand missed, safe with zero weeks |
| Bias | sum(error) / sum(actual) | Positive means too high |

MAPE is not used, because it is undefined when actual demand is zero. If nothing sold in a whole period,
WAPE and bias are stored as empty rather than as zero.

## Replenishment

```
lead-time demand  = forecast demand until a new order would arrive
safety stock      = z(service level) × weekly demand std × √(lead time in weeks)
reorder point     = lead-time demand + safety stock
order-up-to level = forecast demand over (lead time + days between orders) + safety stock
suggested order   = order-up-to level − (stock + on order), if stock + on order ≤ reorder point
```

**Example.** Forecast 70 a week, 50 in stock, 14-day lead time, weekly ordering, safety stock 20. Lead-time
demand is 140, the reorder point is 160 and the order-up-to level is 230. Stock of 50 is below 160, so
the suggestion is 230 − 50 = **180 units**.

The weekly standard deviation covers the last 26 weeks. Past the forecast horizon, the average forecast
week is repeated and the result is flagged.

## Limitations

- **Sales are not demand.** If a product was out of stock, demand is understated, and the data cannot show
  it.
- **Little seasonal evidence.** With 104 weeks, there is one earlier example of each season.
- **No prediction intervals.** A single number hides uncertainty.
- **Missing causes.** Promotions, price changes and large one-off orders are not inputs.
- **Safety stock is approximate.** It assumes roughly normal, independent demand and a fixed lead time.
- **Holidays.** Christmas is the only holiday included, and the forecast weeks after it are hard.
