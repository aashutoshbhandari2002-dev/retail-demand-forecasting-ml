# Project learning guide

Work through one part at a time with the code open. Each topic covers what it is, why it is here, how
it works, the key code, trade-offs, and common mistakes. Every part ends with exercises. If you can do
those without looking, you understand it.

**Suggested order:** Part 1 (the system) → 2 (data) → 3 (forecasting) → 4 (models and evaluation) →
5 (backend) → 6 (dashboard, Docker, tests) → 7 (deployment).

---

# Part 1. The whole system

## 1. Architecture

**The idea.** A retailer wants to know how much of each product will sell in the next four weeks. The
application turns raw invoices into that answer in six steps:

```
file → labelled rows → weekly demand → features → model comparison → forecast → order suggestion
```

**The parts.** Streamlit shows pages. FastAPI receives requests. Services carry out each task. The `ml`
package does the data science. PostgreSQL stores results. MLflow keeps the experiment history.

**Why split it up?** If you know Laravel, this will look familiar:

| Here | Laravel |
|---|---|
| `backend/app/api/` | Routes and controllers |
| `backend/app/schemas.py` | Form requests and API resources |
| `backend/app/services/` | Service classes |
| `backend/app/db/models.py` | Eloquent models |
| `backend/app/db/repository.py` | Repository classes |
| `database/migrations/` | Migrations |
| `BackgroundTasks` | Queued jobs (simpler, and lost on restart) |

The most important rule is that `ml/` imports nothing from `backend/`. You can test a feature without
a server or a database, and you could reuse `ml/` in a scheduled job.

**Trade-off.** More files than a single script. In return, each file has one reason to change.

**Common mistake.** Business rules creeping into routes. Test yourself: "Could I call this rule from a
command-line script?" If not, it is in the wrong layer.

### Exercises
1. Draw the path of one upload from browser to database, naming the file responsible for each step.
2. Where would you add a rule "refuse datasets with under 1,000 rows"? Why there?

---

# Part 2. Data

## 2. How data enters

`POST /datasets/upload` calls `create_dataset` in `services/datasets.py`. It:

1. drops any folder from the filename, so `../../evil.csv` becomes `evil.csv`
2. allows only `.csv` and `.xlsx`
3. copies the upload to disk 1 MB at a time while counting bytes and hashing
4. checks that the content matches the extension (an XLSX file is a ZIP, so it starts with `PK`)
5. inserts a `queued` row, returns `202 Accepted` and processes in the background

**Why 202 and not 200?** The workbook takes minutes to process. A browser would time out, so the API
says "accepted, check back later" and the dashboard polls.

**Why copy in chunks?** `file.read()` would put the entire upload in memory.

**Alternative.** In the cloud, the browser would upload straight to object storage such as S3.

## 3. Validation and cleaning

**Validation** asks "can I use this file?" (`ml/data/loading.py`). **Cleaning** asks "what does each
row mean?" (`ml/data/cleaning.py`).

The central decision is to **label rows, never delete them**:

```python
labels = np.select([condition for ...], [label for ...], default="sale")
```

`np.select` checks conditions in order and the first match wins, like an `if / elif` chain applied to a
million rows at once. Order matters: a duplicated cancellation is labelled `duplicate`.

**Why not delete?** With labels, the counts always add up to the original row count, and you can answer
"what happened to the other 65,720 rows?" With deletion you cannot.

**CSV values are read as text first.** Otherwise Pandas turns the product code `00123` into `123`.
`pd.to_numeric(..., errors="coerce")` then turns "six" into a missing value instead of crashing.

### The voided-sale rule

A customer once ordered 80,995 paper birds and cancelled 12 minutes later. That is not demand. But
which cancellations should remove a sale? This project uses only those **in the same week**.

Suppose a sale in August is cancelled in September. If we remove it from August, then August's data has
been changed by something nobody knew in August. A model trained on that has seen the future. This
really happens in the data: 87,167 units ordered on 9 August 2010 were cancelled on 28 September. We
keep them in August's demand and accept the noise. That is the honest choice.

**Common mistakes.** Dropping rows without counting them. Treating negative quantities as errors when
they are returns. Assuming clean column names.

**Debugging.** Open `labelled.parquet` and look at real rows:
`df[df.record_type == "invalid_price"].sample(10)`.

## 4. Storage

Weekly demand is stored one row per product per week **with activity**. Empty weeks are not stored, which
keeps the table small, so code reading it must fill the gaps with zero. A million labelled rows go to a
Parquet file instead of PostgreSQL, because they are only ever read all at once.

**Parquet** stores data by column. Reading two of ten columns reads only those two.

## 5. Exploratory analysis

EDA means looking before modelling. What it found here, and what each finding changed:

| Finding | Decision |
|---|---|
| The two workbook sheets overlap by nine days | Compare duplicates across sheets |
| Almost no Saturday sales | Forecast weeks rather than days |
| Zero sales in Christmas week | Keep zero weeks, and add a weeks-to-Christmas feature |
| The last day is a Friday | Drop the unfinished week |
| A few enormous orders | Scale demand per product |

### Exercises
1. Change one row of a CSV to have quantity "six". Predict its label, then upload it and check.
2. Why is `returned_units` not subtracted from the forecasting target?

---

# Part 3. Forecasting

## 6. Time-series forecasting

A time series is the same thing measured repeatedly, in order. Forecasting predicts the next values.
What makes it different from ordinary ML is that **order matters**: you may only use the past, and
neighbouring values are related.

## 7. Supervised learning in this project

Supervised learning needs examples with known answers: inputs `X` and target `y`. We create them by
standing at many past weeks:

> At the end of week 40 (the **origin**), knowing weeks 1 to 40, predict week 42 (**horizon** 2).

We know what week 42 was, so that is one training example. Repeat for each product, each origin and each
horizon from 1 to 4, and 104 weeks become about a million examples.

This is the **direct** approach: the horizon is a feature. The alternative is **recursive**: predict
week 41, treat it as real, predict week 42 and so on. Recursive errors feed into later predictions.

One model learns from all products (a **global** model). Most products have too little history for a model
of their own, so sharing patterns helps.

## 8. Choosing the target

The target is **gross weekly units sold, excluding same-week voids**.

- *Why not net of returns?* Returns arrive weeks after the sale, so they belong to a different week's
  demand. The customer did want the product when they bought it.
- *Why not revenue?* You reorder units, not pounds.
- *Why weekly?* Daily product sales are mostly zeros, and orders are placed weekly.

**The limit to admit:** sales are not true demand. If the shelf was empty, we record zero although people
wanted the product. The data cannot show this.

## 9–11. Features, lags and rolling averages

A feature is a number that helps to predict the target (`ml/forecasting/features.py`).

Suppose a product sold `10, 12, 8, 20, 15`, and we stand at the end of the last week:

| Feature | Value | Meaning |
|---|---|---|
| `lag_1` | 15 | The last completed week |
| `lag_2` | 20 | The week before that |
| `mean_4` | (12+8+20+15)/4 = 13.75 | Recent normal level |
| `std_4` | 4.4 | How much it jumps around |
| `horizon` | 1 to 4 | How far ahead we predict |
| `target_week_of_year` | e.g. 48 | Known in advance, as it is only the calendar |

A single lag is noisy. An average is calmer but reacts late. Giving the model both lets it balance them.

**Relative scaling.** One product sells 2 a week and another 2,000. Before training, units are divided by
the product's own 26-week average, so both become "30% above normal". Predictions are multiplied back.
On validation data this cut the scikit-learn model's RMSE in its worst period from 150 to 90.

## 12. Data leakage

**Leakage is using information in training or testing that you would not have when making a real
prediction.** Results look wonderful, then fail in real use.

| Leak | How this project prevents it |
|---|---|
| Random train/test split | Splits are by date |
| A rolling mean that includes the target week | Features read `values[:, :origin + 1]` only |
| Choosing products using the full dataset | Eligibility is recalculated at each origin |
| Correcting old sales with later cancellations | Only same-week cancellations count |
| Choosing a model by its test score | Selection uses validation scores only |

The best protection is a test that tries to break it:

```python
altered[:, origin + 1:] = 1_000_000          # rewrite the future
assert features(altered) == features(panel)  # nothing may change
```

If a feature ever reads the future, this fails. Being able to explain this test is worth more in an
interview than any accuracy figure.

## 13. Chronological validation

```
train ──────────────────► | validate 1 |
train ───────────────────────────────► | validate 2 |
train ────────────────────────────────────────────► | validate 3 |
train ─────────────────────────────────────────────────────────► | TEST |
```

This is **rolling-origin validation**. Each period repeats the real situation: train on the past and
predict four weeks. Three periods are used because one could be lucky.

Validation **chooses** the model. The test period is used once, to **report** how good the choice was. If
you keep adjusting until the test score improves, it has become validation data.

### Exercises
1. Write out every feature by hand for a product that sold `5, 0, 3, 9` (as far as they are defined).
2. Add a deliberate leak: change `origin + 1` to `origin + 2` in `features_at`. Which tests fail?
3. Why does `same_week_last_year` not leak, even for horizon 4?

---

# Part 4. Models and evaluation

## 14. How each model works

**Naive.** Next week equals last week. If a model cannot beat this, it is not worth running.

**Seasonal naive.** Equals the same week last year. Good for stable seasonal products. Poor here, because
many products' popularity changed within a year.

**Moving average.** The mean of the last eight weeks. Smooths noise, and is hard to beat.

**Gradient boosting** (both ML models):

1. Start by predicting the average.
2. Build a small decision tree that predicts the remaining errors.
3. Add a small part of that tree's answer (the **learning rate**, 0.05).
4. Repeat 300 times.

A tree asks questions such as "is `mean_4` above 1.2, and are we under six weeks from Christmas?" Many
small corrections add up to a strong model.

**Histogram** means that values are grouped into about 255 bins, so a tree tests 255 split points and not
a million. XGBoost uses the same idea with different regularisation. `subsample=0.8` shows each tree a
random 80% of rows, which reduces overfitting.

**Why Poisson loss?** Demand is a count: never negative, with bigger products varying more. Poisson loss
fits that shape and estimates the **average**.

## 15. Metrics

For actual `[10, 0, 20]` and forecast `[12, 3, 15]`, the errors are `[+2, +3, −5]`:

| Metric | Calculation | Says |
|---|---|---|
| MAE | (2+3+5)/3 = 3.33 | Typical miss in units |
| RMSE | √((4+9+25)/3) = 3.56 | Like MAE, but large misses count more |
| WAPE | 10/30 = 33% | Total error as a share of total demand |
| Bias | 0/30 = 0% | Whether forecasts run high or low overall |

**Why not MAPE?** It divides by each actual value. The second week sold 0, so MAPE is undefined.

## 16. Reading the results

Always ask, in this order: *Does it beat the baseline? By how much? Is it biased? Is it stable across
periods?*

**The most useful lesson in this project.** Training the models to minimise absolute error brought
average validation WAPE down from about 0.73 to 0.66. It looked like a clear win. But bias fell to around
−30%: forecasts were far too low.

Why? Demand is skewed. With weekly sales of `0, 1, 1, 2, 46`, the median is 1 and the mean is 10.
Absolute error is smallest at the median, so the model learns to say 1. Order 1 a week and you will run
out of stock, because total sales are 50.

So the models use Poisson loss and are selected by RMSE, both of which aim at the mean. **A better score on
the wrong metric is not a better model.**

## 17. MLflow

Without tracking, you soon forget which settings gave which result. `ml/forecasting/tracking.py` creates
one **parent run** per experiment and one **child run** per model, with parameters, metrics and the saved
model file. Open http://localhost:5000 to compare runs.

**Why also store metrics in PostgreSQL?** The dashboard needs fast joins and must work if MLflow is down.
MLflow is the laboratory notebook and PostgreSQL serves the application.

### Exercises
1. Calculate all four metrics by hand for actual `[4, 0, 6]`, forecast `[5, 1, 2]`.
2. A colleague reports "WAPE improved by 5 points". What two questions do you ask?

---

# Part 5. Backend

## 18. FastAPI

FastAPI reads your type hints and does the work from them:

```python
@router.get("/datasets/{dataset_id}")
def get_dataset(repository: RepositoryDep, dataset_id: str) -> DatasetOut:
```

- `dataset_id: str` comes from the URL.
- `RepositoryDep` is **dependency injection**: FastAPI opens a database session, passes it in and closes
  it after the response. Laravel's container does something similar.
- `-> DatasetOut` filters the response and generates the documentation at `/docs`.

Pydantic validates input before your code runs. `horizon: int = Field(4, ge=1, le=12)` means a request for
99 weeks gets a 422 response without any code from you.

**Why `def` and not `async def`?** Our database calls block. FastAPI runs `def` endpoints in a thread pool,
so a slow query does not stop other requests. Blocking inside `async def` freezes the whole server, which
is one of the most common FastAPI mistakes.

## 19. PostgreSQL and SQLAlchemy

SQLAlchemy maps classes to tables. A **session** is a workspace: changes are collected and reach the
database permanently on `commit()`. `rollback()` discards them.

```python
repository.bulk_insert(Product, products)
repository.bulk_insert(WeeklyDemand, weekly)
dataset.status = "ready"
session.commit()        # all of it, or none of it
```

That is a **transaction**. If the second insert fails, no half-loaded dataset is left behind.

- **Composite keys**: `weekly_demand` is identified by dataset + product + week, so the same week cannot
  be stored twice. The key is also an index that makes history lookups fast.
- **N+1 problem**: loading 50 experiments and then each one's models would take 51 queries.
  `selectinload` takes two. This is Eloquent's `with()`.
- **Alembic** is the migration tool. A test checks that migrations and models agree.

**A real bug from this project.** Table columns in the dashboard appeared in the wrong order, though all
tests passed. Tests used SQLite, which keeps the order of JSON keys. PostgreSQL's JSONB does not. The fix
was to list columns explicitly. The lesson is to test against the database you will really use.

### Exercises
1. Add `GET /datasets/{id}/countries`. Decide what belongs in the route and in the service.
2. What would happen if `process_dataset` committed after each insert and then crashed?

---

# Part 6. Dashboard, Docker and tests

## 20. Streamlit

Streamlit runs the **whole page script from top to bottom on every click**. That is its main difference
from React or Vue. Two consequences:

- Anything to be remembered goes in `st.session_state`, such as the chosen dataset.
- Slow calls should be cached with `st.cache_data`.

`@st.fragment(run_every="4s")` reruns one part of the page, which is how upload progress refreshes.

The dashboard talks to the API only through `frontend/api_client.py`, which turns technical errors into
sentences a user can act on. It never touches the database, so it could be replaced without changing the
backend.

## 21. Docker and Compose

An **image** is a packaged application with its dependencies. A **container** is a running image. Compose
starts four together: `db`, `mlflow`, `api` and `dashboard`.

- **Layer caching**: requirements are copied and installed before the code, so changing code does not
  reinstall packages.
- **Service names are hostnames**: inside Docker the API reaches the database at `db:5432`. `localhost`
  inside a container means that container itself, which catches everyone once.
- **Volumes** keep data when containers are replaced. `docker compose down` keeps them, and
  `docker compose down -v` deletes them.
- **Health checks** make the API wait until PostgreSQL really accepts connections.

**Debugging:** `docker compose ps`, then `docker compose logs api`.

## 22. Testing

- **Unit tests** check one rule quickly, such as the metrics calculated by hand.
- **Integration tests** send real HTTP requests through the app to a real database.

Tests that check *meaning* are the most valuable: features ignore the future, row labels add up to the
total, the saved model reproduces the stored forecast, and errors do not reveal secrets.

### Exercises
1. Break the leakage rule on purpose and watch the test catch it.
2. Stop the `mlflow` container and train. What happens, and which code makes that so?

---

# Part 7. Deployment

## 23. Deploying and scaling

**None of this is built.** It is how you would answer "what next?"

1. **Security first**: user accounts, HTTPS, a secrets manager and upload rate limits.
2. **Managed PostgreSQL** with backups, and object storage for files.
3. **A job queue** (Celery or RQ) with separate workers. Jobs now run in the API process and are lost on
   restart. This is the main barrier to running two API copies.
4. **CI**: run tests on every push.
5. **Monitoring**: compare forecasts with actual sales each week. If error rises, retrain.

Scale the part that is slow. Here that is training, so add workers before API copies.

---

# Check yourself

You are ready for interviews when you can do these without notes:

- [ ] Explain the project in two minutes to a non-technical person
- [ ] Draw the architecture and follow one request through it
- [ ] Define leakage and describe the test that prevents it
- [ ] Explain why lower WAPE was worse
- [ ] State the real results, including where a simple baseline does well
- [ ] Name three weaknesses and how you would fix each
- [ ] Fix a failing test that someone else introduced
