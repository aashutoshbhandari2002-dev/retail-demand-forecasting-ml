# Decisions

Each entry gives the choice, the reason and the cost.

### 1. Label rows instead of deleting them
Every total can be traced to the source file. **Cost:** the labelled file is as large as the original.

### 2. Forecast gross weekly units
Returns arrive weeks after a sale and belong to a different week's demand, so they are reported
separately. Weekly totals suit ordering cycles and contain fewer zeros than daily ones. **Cost:** gross
demand slightly overstates what finally leaves the business.

### 3. Remove a cancelled sale only when cancelled in the same week
Later cancellations were unknown at forecast time, so using them would be leakage. **Cost:** some large
orders that were cancelled later stay in the data. The biggest is 87,167 units from August 2010.

### 4. One direct, global model
One model covers all products and horizons. Most products are too sparse for their own model, and direct
forecasts avoid feeding predictions back in. **Cost:** about a million training rows and minutes of
training.

### 5. Scale demand by each product's recent level
Compared on the three validation periods only. Figures are averages, except the last column.

| Variant | RMSE | WAPE | Bias | Worst RMSE |
|---|---:|---:|---:|---:|
| XGBoost, raw units | 85.5 | 0.733 | −0.018 | 99.2 |
| XGBoost, relative | 84.8 | 0.732 | −0.002 | 99.1 |
| Scikit-learn, raw units | 110.3 | 0.780 | +0.018 | 150.2 |
| Scikit-learn, relative | 84.7 | 0.734 | +0.003 | 97.8 |

These comparisons ran directly on Windows. The README figures come from the Docker stack, and tree models
differ slightly between the two (84.8 against 84.6 for XGBoost).

The change made little difference to XGBoost but stabilised the scikit-learn model.

### 6. Poisson loss, and selection by RMSE
Training on absolute error gave the best WAPE and unusable forecasts:

| Loss (relative target) | RMSE | WAPE | Bias |
|---|---:|---:|---:|
| XGBoost, Poisson | 84.8 | 0.732 | −0.002 |
| XGBoost, absolute error | 86.3 | 0.660 | **−0.288** |
| Scikit-learn, Poisson | 84.7 | 0.734 | +0.003 |
| Scikit-learn, absolute error | 87.2 | 0.658 | **−0.354** |

Absolute error is smallest at the median, which for skewed demand is far below the mean. Ordering to such
a forecast would cause shortages. RMSE is smallest at the mean, which replenishment needs. **Cost:** RMSE
gives more weight to products that sell in volume. All metrics are still shown.

This choice was made after seeing validation results. It is worth knowing that on validation WAPE alone,
the 8-week moving average (0.729) is marginally ahead of both ML models.

### 7. The test period and its limits
The final four weeks never influence selection in the code. During development, one early comparison of
the first model versions did print test results. The later choices in 5 and 6 used validation periods
only. Four weeks is also a small sample, so the test score is a check and not a guarantee.

### 8. Background tasks instead of a queue
Enough for one local user, with no extra services. **Cost:** jobs do not survive a restart. They are
marked as failed at startup.

### 9. MLflow failures do not fail training
Tracking is a record of the work. Losing it should not discard a finished experiment.

### 10. SQLite for fast tests, PostgreSQL for the real check
The same suite runs on both. SQLite missed one difference (JSONB does not keep key order), which is why the
PostgreSQL run and a look at the real dashboard matter.

### 11. Calamine instead of openpyxl for reading workbooks
Chosen to keep memory and time manageable for a workbook with over a million rows.

### 12. No accounts and no cloud deployment
This is a local application. Ports are opened on `127.0.0.1` only. It should not be put on the internet
without authentication.
