# API

Interactive documentation is at `http://localhost:8000/docs` while the API is running.

| Method and path | Purpose | Success |
|---|---|---|
| `GET /health/live` | Is the process running? | 200 |
| `GET /health/ready` | Can it reach the database? | 200 |
| `POST /datasets/upload` | Upload a CSV or XLSX file | 202 |
| `GET /datasets` | List datasets | 200 |
| `GET /datasets/{id}` | One dataset and its status | 200 |
| `GET /datasets/{id}/profile` | Quality report and exploratory summary | 200 |
| `GET /datasets/{id}/products` | Search, sort and page products | 200 |
| `GET /datasets/{id}/products/{code}/history` | Weekly history of one product | 200 |
| `POST /experiments/train` | Train and compare models | 202 |
| `GET /experiments` | List experiments, optionally by `dataset_id` | 200 |
| `GET /experiments/{id}` | Status, periods and metrics of every model | 200 |
| `GET /experiments/{id}/ineligible-products` | Products not forecast, and why | 200 |
| `GET /experiments/{id}/holdout-predictions/{code}` | Test predictions next to actual demand | 200 |
| `GET /forecasts/{experiment_id}` | Forecasts, optionally by `stock_code` | 200 |
| `POST /inventory/recommendations` | Replenishment suggestions | 200 |

Lists accept `limit` (1 to 500) and `offset`, and return `items`, `total`, `limit` and `offset`.

## Errors

Every error is JSON with a `detail` field. Stack traces are never returned.

| Status | Meaning |
|---|---|
| 404 | Unknown dataset, experiment or product |
| 409 | The dataset or experiment is unfinished or failed |
| 413 | File larger than `MAX_UPLOAD_MB` |
| 415 | Not a CSV or XLSX file, or the content does not match the extension |
| 422 | Invalid input, with `detail` listing each field |
| 503 | Database unavailable |

## Examples

Uploading and training take minutes, so both return `202 Accepted` at once. Poll the matching
`GET` endpoint until `status` is `ready` or `failed`.

```bash
curl -F "file=@sales.csv" -F "name=Spring sales" http://localhost:8000/datasets/upload

curl -X POST http://localhost:8000/experiments/train \
  -H "Content-Type: application/json" \
  -d '{"dataset_id": "<id>", "horizon": 4, "validation_folds": 3, "models": ["naive", "xgboost"]}'

curl "http://localhost:8000/forecasts/<experiment_id>?stock_code=85123A"

curl -X POST http://localhost:8000/inventory/recommendations \
  -H "Content-Type: application/json" \
  -d '{"experiment_id": "<id>", "service_level": 0.95,
       "items": [{"stock_code": "85123A", "current_stock": 200, "lead_time_days": 14}]}'
```

The naive model is always trained, even when not requested, so every result has a reference.
