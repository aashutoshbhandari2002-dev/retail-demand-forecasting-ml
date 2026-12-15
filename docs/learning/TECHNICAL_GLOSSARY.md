# Technical glossary

Short definitions, each tied to this project.

| Term | Meaning | Here |
|---|---|---|
| **202 Accepted** | Work has started but is not finished | Uploads and training |
| **Alembic** | Versioned database schema changes | `database/migrations/` |
| **API** | How programs talk to each other | FastAPI over HTTP |
| **Artefact** | A file produced by training | `model.joblib` in MLflow |
| **Backtest** | Testing forecasts on past periods | Rolling-origin folds |
| **Baseline** | A simple method used as a reference | Naive, seasonal naive, moving average |
| **Bias** | Systematic over- or under-forecasting | Sum of errors ÷ total demand |
| **Composite key** | A primary key of several columns | Dataset + product + week |
| **Container** | A running, isolated image | `api`, `db`, `mlflow`, `dashboard` |
| **Data leakage** | Using information unavailable at prediction time | Blocked by slicing at the origin |
| **Dependency injection** | A function receives what it needs | `RepositoryDep` |
| **Direct forecasting** | Predicting each horizon straight from known data | `horizon` is a feature |
| **Eligibility** | Enough history to be forecast | 26 weeks, 12 with sales, sold recently |
| **Feature** | A model input | `lag_1`, `mean_8` |
| **Fold** | One train-and-validate round | Three by default |
| **Global model** | One model for many series | All products share one model |
| **Gradient boosting** | Trees added one by one, each correcting the last | scikit-learn and XGBoost |
| **Holdout / test set** | Data used only for the final check | The last four complete weeks |
| **Horizon** | How far ahead a forecast looks | 1 to 4 weeks |
| **Hyperparameter** | A setting chosen before training | Learning rate, tree depth |
| **Idempotent** | Repeating it has no further effect | `GET` requests, not uploads |
| **Intermittent demand** | Many weeks of zero sales | Most products |
| **JSONB** | PostgreSQL's binary JSON. Key order is not kept | Quality report |
| **Lag** | A value from an earlier week | `lag_4` is four weeks back |
| **Lead time** | Days from ordering to delivery | Entered by the user |
| **MAE** | Mean size of the errors | In units |
| **MAPE** | Mean percentage error, undefined at zero demand | Not used |
| **Migration** | A scripted schema change | `0001_initial_schema.py` |
| **MLflow** | Records parameters, metrics and models | One parent run, one child per model |
| **N+1 queries** | One query per row by accident | Avoided with `selectinload` |
| **Origin** | The week a forecast is made from | Last known week |
| **ORM** | Maps classes to tables | SQLAlchemy |
| **Overfitting** | Learning noise instead of pattern | Limited by leaf sizes and a low learning rate |
| **Panel** | Many time series together | Products × weeks |
| **Parquet** | Column-based file format | `labelled.parquet` |
| **Poisson loss** | A loss for counts that targets the mean | Both ML models |
| **Pydantic** | Validation from type hints | `backend/app/schemas.py` |
| **Regularisation** | Penalties that keep a model simple | `reg_lambda` |
| **Reorder point** | Stock level that triggers an order | Lead-time demand + safety stock |
| **RMSE** | Error measure that punishes large misses | Used to choose the model |
| **Rolling-origin validation** | Repeated validation moving through time | `chronological_splits` |
| **Safety stock** | Extra stock against uncertainty | z × std × √lead time |
| **Seasonality** | A pattern that repeats each year | Pre-Christmas peak |
| **Service level** | Target chance of not running out in a lead time | 95% by default |
| **Session** | SQLAlchemy's unit of work | One per request |
| **Skewed** | A few very large values | Weekly demand |
| **SKU** | One distinct product | `stock_code` |
| **Stock position** | Stock on hand + on order | Compared with the reorder point |
| **Transaction** | All changes succeed, or none do | Saving a dataset |
| **Voided sale** | Sale cancelled in full in the same week | Excluded from demand |
| **Volume** | Docker storage that outlives containers | `postgres_data` |
| **WAPE** | Total absolute error ÷ total demand | Reported, not used to choose |
