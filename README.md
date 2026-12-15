# Retail Demand Forecasting

[![Tests](https://github.com/aashutoshbhandari2002-dev/retail-demand-forecasting-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/aashutoshbhandari2002-dev/retail-demand-forecasting-ml/actions/workflows/tests.yml)

Upload retail transactions, check their quality, compare forecasting models, and predict how many units of
each product will sell over the coming weeks. Add your stock levels and lead times to get order
suggestions.

![Forecast for one product](docs/images/forecast.jpg)

## The problem

A retailer must decide how much of each product to order before knowing how much will sell. Too little
loses sales, and too much ties up money. Raw invoice data does not answer the question directly: it
contains duplicates, cancelled orders, returns, postage lines and thousands of products that sell
irregularly.

This project covers the whole path from raw invoices to a forecast with a measured error.

## Results

Measured on one run over the full public dataset: 104 complete weeks, 2,642 products forecast, four weeks
ahead. The model is chosen on three validation periods (15 August to 6 November 2011) and then checked on
the final four weeks (7 November to 4 December 2011).

| Model | Validation RMSE | Validation WAPE | Test RMSE | Test WAPE | Test bias |
|---|---:|---:|---:|---:|---:|
| **XGBoost (chosen)** | **84.6** | 73.4% | **99.0** | **58.3%** | −4.8% |
| Gradient boosting (scikit-learn) | 84.7 | 73.4% | 101.2 | 58.6% | −6.1% |
| Moving average, 8 weeks | 87.3 | **72.9%** | 104.5 | 62.4% | −15.0% |
| Naive, last week | 112.2 | 90.7% | 126.3 | 72.1% | −4.5% |
| Seasonal naive, last year | 178.3 | 117.2% | 138.9 | 93.1% | +25.9% |

RMSE is in units per product per week. Lower is better for both RMSE and WAPE.

**What this shows**

- XGBoost's test RMSE is 22% lower than the naive forecast, but only 5% lower than a simple moving average.
- On validation WAPE the moving average is slightly *ahead*. It also under-forecasts more (−13%
  validation bias against +1%).
- Product-level weekly demand is hard to predict. Errors of 58% of volume mean that forecasts support a
  decision and should not replace it.
- Training directly for WAPE brought it down to about 66% on validation, but made forecasts around 30% too
  low. [Why RMSE chooses the model](docs/DECISIONS.md#6-poisson-loss-and-selection-by-rmse).

## Features

- CSV and XLSX upload with size, type, content and column checks
- Data quality report in which every row is labelled and none is deleted
- Sales analysis by week, day, country and product
- Five models compared with rolling-origin validation and a separate test period
- Forecasts for 1 to 12 weeks, with a reason given for every product that cannot be forecast
- Replenishment suggestions from your own stock figures
- Experiment tracking in MLflow

| Data quality | Model comparison |
|---|---|
| ![Data quality](docs/images/data-quality.jpg) | ![Experiments](docs/images/experiments.jpg) |

## Architecture

```mermaid
flowchart LR
    U[Browser] --> S[Streamlit]
    S -- REST --> A[FastAPI]
    A --> V[Services]
    V --> P[(PostgreSQL)]
    V --> M[Data and ML package]
    V --> T[MLflow]
```

| Folder | Contents |
|---|---|
| `frontend/` | Streamlit dashboard, which talks only to the API |
| `backend/` | FastAPI routes, services, repository and tables |
| `ml/` | Cleaning, features, models, validation and stock formulas |
| `database/` | Alembic migrations |
| `scripts/` | Dataset download and loading |
| `tests/` | Unit and integration tests |
| `docs/` | Guides listed below |

**Stack:** Python 3.13, Pandas, scikit-learn, XGBoost, MLflow, FastAPI, SQLAlchemy, Alembic, PostgreSQL,
Streamlit, Plotly, Docker Compose, pytest.

## Run with Docker

You need Docker Desktop with about 4 GB of memory, and Python for the two dataset scripts.

```powershell
Copy-Item .env.example .env      # then change the password in .env (it appears twice)
docker compose up -d --build --wait
```

| Service | Address |
|---|---|
| Dashboard | http://localhost:8501 |
| API documentation | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |

If a port is taken, change it in `.env`.

Load the sample data:

```powershell
pip install httpx
python -m scripts.download_dataset
python -m scripts.load_sample_dataset
```

If the download fails, get the file from the
[dataset page](https://archive.ics.uci.edu/dataset/502/online+retail+ii), unzip it and save it as
`data/raw/online_retail_II.xlsx`. Then start training on the **Model training** page.

On the 8-core laptop used for development, processing the sample took about 6 minutes and training all
models about 30.

```powershell
docker compose down        # stop and keep the data
docker compose down -v     # stop and delete all data
```

## Run without Docker

PostgreSQL is still needed. `docker compose up -d db` is the quickest way to get it.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements/dev.txt
Copy-Item .env.example .env
alembic upgrade head
uvicorn backend.app.main:app
```

In a second terminal:

```powershell
.venv\Scripts\Activate.ps1
python -m streamlit run frontend/app.py
```

## Tests

```powershell
python -m pytest
```

Tests cover data handling, features, models, the API, the database and every dashboard page. The most
important ones rewrite future weeks and check that no feature, product selection or model choice changes.
GitHub Actions runs the suite on SQLite and the integration tests again on PostgreSQL. See
[testing](docs/TESTING.md).

## Method in short

- **Target:** units sold per product per week, excluding orders cancelled in the same week. Returns are
  reported separately.
- **Features:** past demand up to the forecast date, plus the calendar.
- **Validation:** always train on the past and test on the weeks after it.
- **Models:** three baselines and two gradient boosting models that predict demand relative to each
  product's usual level.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Data dictionary and cleaning rules](docs/DATA_DICTIONARY.md)
- [Machine-learning methodology](docs/ML_METHODOLOGY.md)
- [API](docs/API.md)
- [Decisions and trade-offs](docs/DECISIONS.md)
- [Testing](docs/TESTING.md)
- [Learning guide](docs/learning/PROJECT_LEARNING_GUIDE.md)

## Known limitations

- Sales are not true demand. The dataset has no stock levels, so lost sales cannot be seen.
- Two years of data gives only one earlier example of each season.
- There are no prediction intervals, and promotions and prices are not model inputs.
- Background jobs run inside the API process and do not survive a restart.
- There are no user accounts. The application is meant for local use and has not been deployed.
- Sales values are shown in pounds, whatever the uploaded data uses.

## Possible next steps

- Prediction intervals, and safety stock based on forecast error
- Price and promotion features
- Grouped forecasts for products that sell rarely
- A job queue with separate workers
- Tracking forecast accuracy as new sales arrive

## Data source

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The dataset is not included in this repository.

## Author

Aashutosh Bhandari
