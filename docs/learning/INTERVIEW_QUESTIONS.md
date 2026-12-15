# Interview questions

Say each answer aloud in your own words. These are starting points, not scripts: an interviewer's
follow-up will quickly find a memorised answer. Questions marked ★ come up most often.

---

## Beginner

**★ What does your project do?**
It takes retail transactions, checks and cleans them, compares forecasting models and predicts weekly
units per product for the next four weeks. If you add stock levels and lead times, it suggests what to
reorder. It has a FastAPI backend, PostgreSQL, a Streamlit dashboard and MLflow tracking.

**★ What is supervised learning?**
Learning from examples where the answer is known. My inputs describe a product's past sales and the
answer is its sales in a later week.

**What is a Pandas DataFrame, and why avoid looping over rows?**
A table held in memory by column. Built-in operations run in compiled code across a whole column, while a
Python loop handles one row at a time. With a million rows that is seconds against minutes.

**What does `groupby` do?**
Splits rows into groups, calculates something for each and combines the results. I group by product and
week, then sum quantity to get weekly demand.

**What is a virtual environment for?**
It keeps one project's package versions separate from another's.

**What is a primary key?**
The column or columns that uniquely identify a row. `weekly_demand` uses three: dataset, product and week.

**Explain an inner join and a left join.**
An inner join returns only rows that match on both sides. A left join keeps every row on the left and
fills in nulls where there is no match.

**What is REST?**
A style of API where URLs identify resources and HTTP methods say what to do. `GET /datasets` reads a
list and `POST /datasets/upload` creates one.

**Explain 200, 202, 404, 409, 422 and 500.**
OK; accepted but unfinished; not found; conflict with current state, such as asking for forecasts before
training ends; invalid input; and a server fault.

**What is Docker?**
A way to package an application with everything it needs, so it runs the same on another machine. An image
is the package and a container is a running copy.

**What is a baseline model?**
A simple reference method. Mine include "repeat last week". Without it, an error figure means nothing.

---

## Intermediate

**★ What is data leakage, and how did you prevent it?**
Using information that would not exist at prediction time. I split by date, compute features only from
weeks up to the forecast origin, recheck product eligibility at each origin, and select on validation
data only. I also have a test that replaces all future values with a million and asserts that no feature
changes.

**★ Why not use a random train/test split?**
It would train on weeks after the test weeks. The model could effectively fill a gap between known
values, which is much easier than forecasting, so the score would be too good.

**★ Why WAPE and not MAPE?**
MAPE divides by each actual value, so it is undefined for a week with no sales, and most of my products
have those. WAPE divides total error by total demand.

**★ Why did you choose the model by RMSE?**
Replenishment needs the average demand, and squared error is lowest at the mean. Absolute error, and so
WAPE, is lowest at the median. My demand is skewed, so the median is far below the mean. When I trained
on absolute error, WAPE improved from about 0.73 to 0.66 but forecasts ran about 30% too low.

**Explain gradient boosting.**
It builds small decision trees one after another. Each is fitted to reduce the errors left so far, and
only a fraction of its answer is added. Many weak trees make a strong model. The risks are overfitting
and less interpretability.

**What is a lag feature? What about the first weeks?**
An earlier value used as an input. At the start of a product's history some lags do not exist, so they are
missing. Both tree libraries handle missing values. I also require 26 weeks of history.

**How did you handle returns and cancellations?**
I kept them separate. Demand is gross sales. Cancellations count as returns. The exception is a sale
cancelled in full in the same week by the same customer, which I treat as an order-entry error.

**Why the same week only?**
A cancellation in a later week was not known when the forecast would have been made. Using it to correct
past demand would be leakage.

**What is dependency injection in FastAPI?**
An endpoint declares what it needs, and FastAPI creates and cleans it up. I use it for database sessions.
Tests can replace a dependency, which is how I simulate a database failure.

**`def` or `async def` in FastAPI?**
`async def` suits non-blocking I/O. My SQLAlchemy calls block, so I use `def`, which FastAPI runs in a
thread pool. A blocking call inside `async def` would stop the event loop for everyone.

**What is the N+1 problem?**
Fetching a list and then running one more query per item. I use `selectinload` to fetch all model runs in
one extra query.

**What is a transaction, and where do you use one?**
A group of changes that all succeed or all fail. Products, weekly demand and the "ready" status are
committed together, so a crash cannot leave half a dataset.

**What does MLflow give you?**
A record of settings, metrics and the model file for each experiment, so I can compare and reproduce runs.

**How does your dashboard show the progress of a long job?**
The API returns 202 with an ID and works in the background. The dashboard asks for the status every four
seconds.

**Write SQL for the top five products by revenue in one dataset.**
```sql
SELECT stock_code, SUM(revenue) AS revenue
FROM weekly_demand
WHERE dataset_id = :id
GROUP BY stock_code
ORDER BY revenue DESC
LIMIT 5;
```

---

## Advanced

**★ Your ML models barely beat a moving average. Was it worth it?**
Give the exact figures from the README. The gain is small, and I say so. Two years of data offers one
earlier example of each season, most products sell irregularly, and there is no price, promotion or stock
data. A business should compare the gain with the cost of running it. The evaluation framework is the
lasting value: it would show at once if better data helped.

**★ Direct or recursive multi-step forecasting?**
Recursive predicts one step and feeds it back, so errors build up and the model sees its own predictions.
Direct predicts each horizon from real data. I use direct with the horizon as a feature, so one model
covers all four weeks. The cost is a training set about four times larger.

**Why one global model rather than one per product?**
Most products have too few observations to fit a model of their own. A shared model learns common patterns
such as the pre-Christmas rise. I scale by each product's level so that large products do not dominate.

**Why divide the target by the product's average and then weight by it?**
Dividing lets products of any size share patterns. On its own, it would make a 10% miss on a tiny product
as important as on a best-seller. Weighting by the level brings the loss back to units.

**What is survivorship bias, and where could it appear here?**
Studying only what survived. If I chose products using the full dataset, the backtest would contain only
those still selling at the end. I recheck eligibility using the data known at each origin.

**Is your test set still unbiased?**
Mostly, and the caveat matters. While building the first version I ran one check that included the test
period. Later choices, such as scaling and loss, were compared on validation periods only. One four-week
test is also a small sample. I would confirm on new data.

**How is safety stock calculated, and what is wrong with the formula?**
z × weekly standard deviation × √lead time in weeks. It assumes independent, roughly normal demand and a
fixed lead time. Real demand is skewed and intermittent, and suppliers are late. A better version would
use forecast errors or a simulated demand distribution.

**What happens if the API restarts during training?**
The job is lost, because it runs in that process. At startup, unfinished jobs are marked as failed with a
message to retry. The fix is a queue with separate workers.

**How would you scale to 100 times the data?**
Measure first. Likely steps: object storage and a job queue, processing with Polars, DuckDB or Spark,
partitioning `weekly_demand` by dataset, and fewer training origins or a GPU for XGBoost.

**Loading a joblib model is a security risk. Why?**
It uses pickle, which can run code while loading. I only load files that my own application created. For
models from elsewhere I would use a safer format such as XGBoost JSON or skops.

**How would you monitor this in production?**
Compare each forecast with actual sales once the week ends, and track error and bias by product group
against the naive forecast. Alert when the advantage over naive disappears, and check input data for
changes.

**Tell me about a bug you found.**
Dashboard tables had columns in the wrong order although every test passed. Tests ran on SQLite, which
keeps JSON key order. PostgreSQL's JSONB does not. I made column order explicit. It taught me to check
against the real database and look at the real screen.

**Tell me about something surprising in the data.**
Returns jumped in late September 2010. One customer had cancelled 87,167 units ordered seven weeks
earlier. I could have removed the order, but no forecast made in August could have known. I left it in and
documented it.

**Debugging: forecasts are suddenly all zero. What do you check?**
Work backwards. Are zeros in the database, or only on screen? Did the last weeks of data arrive? Is the
final week incomplete? Did product codes change format and fail to match? Then compare feature values with
the last good experiment in MLflow.

**What would you do differently?**
Prediction intervals, since a single number hides uncertainty. Then CI, a job queue, and forecasts grouped
by category for products that sell rarely.

---

## Mock interview plan

1. **Session 1, project story:** architecture, problem, decisions
2. **Session 2, data and SQL:** Pandas, cleaning, queries
3. **Session 3, forecasting:** leakage, validation, metrics
4. **Session 4, backend:** FastAPI, SQLAlchemy, errors
5. **Session 5, advanced:** scaling, weaknesses, debugging
6. **Session 6, full mixed interview**

Answers are marked out of 10: accuracy 4, use of a real project example 3, clarity 2, honesty about
limits 1. Repeat any session below 7.
