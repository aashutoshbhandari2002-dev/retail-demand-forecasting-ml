"""Settings read from environment variables or a local .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://retail:change-me@localhost:5432/retail"
    storage_dir: Path = Path("storage")
    max_upload_mb: int = 200
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment: str = "retail-demand-forecasting"
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
