"""Application settings.

Values come from environment variables with the ``NEUROGUARD_`` prefix, or
from ``backend/.env``. The defaults run on Windows with no server install.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration for the NEUROGUARD AI backend."""

    model_config = SettingsConfigDict(
        env_prefix="NEUROGUARD_",
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "NEUROGUARD AI"
    app_version: str = "2.0.0"
    api_v1_prefix: str = "/api/v1"
    environment: str = "development"

    database_url: str = "sqlite:///./data/neuroguard.db"
    cors_origins: Annotated[list[str], NoDecode] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    data_dir: Path = Path("./data")
    upload_dir: Path = Path("./data/uploads")
    model_dir: Path = Path("./models")
    report_dir: Path = Path("./reports")

    max_upload_mb: int = 512
    admin_token: str | None = None
    nvidia_api_key: str | None = None
    nvidia_api_base_url: str = "https://integrate.api.nvidia.com/v1"
    nemotron_model: str = "nvidia/llama-3.1-nemotron-ultra-253b-v1"
    nemotron_timeout_seconds: float = 90.0

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    def resolve(self, path: Path) -> Path:
        """Make a stored path absolute, relative to the backend folder."""
        return path if path.is_absolute() else (BACKEND_ROOT / path).resolve()

    def ensure_directories(self) -> None:
        """Create every directory the app writes to."""
        for path in (
            self.data_dir,
            self.upload_dir,
            self.model_dir,
            self.report_dir,
        ):
            self.resolve(path).mkdir(parents=True, exist_ok=True)

    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
