FROM python:3.13-slim

# XGBoost needs the OpenMP runtime, which the slim image leaves out.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# Copied before the code, so a code change does not reinstall every dependency.
COPY requirements/backend.txt requirements/backend.txt
RUN pip install --no-cache-dir -r requirements/backend.txt

COPY alembic.ini ./
COPY database database
COPY ml ml
COPY backend backend

RUN useradd --create-home app && mkdir -p /storage /mlflow && chown app /storage /mlflow
USER app
EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
