FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app

COPY requirements/frontend.txt requirements/frontend.txt
RUN pip install --no-cache-dir -r requirements/frontend.txt

COPY .streamlit .streamlit
COPY frontend frontend

RUN useradd --create-home app
USER app
EXPOSE 8501
CMD ["streamlit", "run", "frontend/app.py", "--server.address", "0.0.0.0"]
