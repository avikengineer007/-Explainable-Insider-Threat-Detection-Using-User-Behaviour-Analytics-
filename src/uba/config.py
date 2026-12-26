"""Application configuration loaded from environment variables."""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"
    pseudonym_secret: str = "dev-pseudonym-secret-change-in-prod"
    jwt_secret: str = "dev-jwt-secret-change-in-prod"
    jwt_algorithm: str = "HS256"

    database_url: str = "sqlite:///./data/uba.db"
    cert_data_dir: Path = Path("./data/cert_r4.2")
    processed_data_dir: Path = Path("./data/processed")
    artifacts_dir: Path = Path("./artifacts")


settings = Settings()
