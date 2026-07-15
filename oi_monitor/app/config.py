"""Application configuration, loaded from environment / .env."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Dhan credentials (server-side only)
    dhan_access_token: str = ""
    dhan_client_id: str = ""

    # Data source
    use_mock: bool = False

    # Optional access gate
    app_access_key: str = ""

    # Polling / history
    poll_interval_seconds: float = 3.0
    oi_retention_seconds: float = 480.0

    # Rolling OI-change windows (seconds). Order defines column order in the UI.
    oi_windows: tuple[int, ...] = (60, 180, 300)

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    @property
    def live_enabled(self) -> bool:
        """True when we have what we need to talk to the real Dhan API."""
        return bool(self.dhan_access_token and self.dhan_client_id)

    @property
    def effective_mock(self) -> bool:
        """Use mock data if explicitly requested or if creds are missing."""
        return self.use_mock or not self.live_enabled


@lru_cache
def get_settings() -> Settings:
    return Settings()
