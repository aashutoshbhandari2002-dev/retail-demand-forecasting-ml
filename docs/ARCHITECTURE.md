# Architecture

## Components

```mermaid
flowchart LR
    U[Browser] --> S[Streamlit dashboard]
    S -- HTTP / JSON --> A[FastAPI]
    A --> V[Services]
    V --> R[Repository]
    R --> P[(PostgreSQL)]
    V --> M[ml package]
    V --> F[/File storage/]
    V --> T[MLflow]
```

| Layer | Location | Responsibility | Must not |
|---|---|---|---|
| Dashboard | `frontend/` | Show data and collect input | Read the database or import `ml` |
| Routes | `backend/app/api/` | HTTP: parse, validate, choose a status code | Contain business rules |
| Services | `backend/app/services/` | Use cases: upload, train, recommend | Write SQL |
| Repository | `backend/app/db/repository.py` | Every query | Know about HTTP |
| ML package | `ml/` | Cleaning, features, models, evaluation, stock formulas | Know about HTTP or the database |
| Migrations | `database/migrations/` | Versioned schema changes | |

Dependencies point one way: routes → services → repository and `ml`. Because `ml` knows nothing
about the web or the database, its tests run in seconds on small in-memory tables.

## Upload

```mermaid
sequenceDiagram
    participant D as Dashboard
    participant A as API
    participant B as Background job
    participant P as PostgreSQL
    D->>A: POST /datasets/upload
    A->>A: Check extension, size and content
    A->>P: Insert dataset (queued)
    A-->>D: 202 Accepted + id
    A->>B: Start processing
    B->>B: Load, label every row, aggregate
    B->>P: Products, weekly demand, quality report (one transaction)
    loop Every 4 seconds
        D->>A: GET /datasets
        A-->>D: queued / running / ready / failed
    end
```

Training follows the same pattern through `POST /experiments/train`.

## Where data lives

| Data | Place | Why |
|---|---|---|
| Original upload | `storage/datasets/<id>/original.*` | Never modified, so any result can be reproduced |
| Labelled rows | `storage/datasets/<id>/labelled.parquet` | About a million rows, only read in bulk: columnar files suit this |
| Weekly demand, products | PostgreSQL | Filtered, sorted and paged by the API |
| Quality report, chart summaries | PostgreSQL JSONB | Written once and always read whole |
| Metrics, forecasts, holdout predictions | PostgreSQL | Queried by experiment and product |
| Parameters, metrics, model file | MLflow | Experiment history and artefacts |

```mermaid
erDiagram
    datasets ||--o{ products : contains
    datasets ||--o{ weekly_demand : contains
    datasets ||--o{ experiments : "is used by"
    experiments ||--|{ model_runs : compares
    experiments ||--o{ forecasts : produces
    experiments ||--o{ ineligible_products : excludes
    model_runs ||--o{ holdout_predictions : "is checked by"
```

## Background work

Parsing and training run in the API process with FastAPI `BackgroundTasks`. A lock allows one heavy
job at a time, which limits memory use. If the process stops, the job is lost, so at startup the API
marks unfinished jobs as failed rather than leaving them "running" for ever.

This suits one local user. With several users or API replicas, jobs should move to a queue such as
Celery or RQ with separate workers. Only the two `background.add_task` calls and the lock would
change, because the jobs are already plain functions that take an id.

## Failure behaviour

- Expected problems raise an `AppError` with a safe message and a matching status code.
- Unexpected errors are logged in full. The client sees only a generic message.
- Each job writes its results in one transaction, so a failure leaves no half-saved data.
- If MLflow is down, training still succeeds and the experiment shows "Not recorded".
