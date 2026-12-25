"""Application settings loaded from environment variables and .env."""

from functools import lru_cache

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for Tomato AI Platform services.

    Sensitive fields use SecretStr so accidental repr/logging never leaks keys or DSNs.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: SecretStr = SecretStr("postgresql://tomato:tomato@localhost:5432/tomato")
    db_statement_cache_size: int | None = None
    redis_url: SecretStr = SecretStr("redis://localhost:6379/0")

    host: str = "0.0.0.0"
    port: int = 8000

    usd_inr: int = 90
    platform_daily_cap_inr: int = 60

    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    eval_hooks_enabled: bool = False

    @field_validator("db_statement_cache_size", mode="before")
    @classmethod
    def _empty_str_to_none_int(cls, value: object) -> object:
        if value == "":
            return None
        return value

    @field_validator("gemini_api_key", "groq_api_key", "anthropic_api_key", mode="before")
    @classmethod
    def _empty_str_to_none_secret(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    def effective_statement_cache_size(self) -> int | None:
        """Return asyncpg statement_cache_size, disabling it automatically for Neon poolers."""
        if self.db_statement_cache_size is not None:
            return self.db_statement_cache_size
        dsn = self.database_url.get_secret_value()
        if "-pooler." in dsn or "-pooler-" in dsn:
            return 0
        return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
