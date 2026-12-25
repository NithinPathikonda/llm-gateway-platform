"""Application settings read from environment variables and the local ``.env`` file.

Used at startup by both ``gateway/app.py`` and ``control/app.py`` via ``get_settings()``.
Secrets use ``SecretStr`` so accidental prints or logs show ``**********``, and
``free_tier_only=True`` drops paid provider keys at load time so they cannot be called.
"""

from functools import lru_cache

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Providers with no free plan: every request to them costs money.
PAID_PROVIDERS = ("anthropic",)


class Settings(BaseSettings):
    """All runtime configuration, with defaults that suit local development.

    Each field is read from the environment variable of the same name in capitals:
    ``redis_url`` comes from ``REDIS_URL``. See .env.example for what each one does.

    Secrets use SecretStr, which prints as ``**********`` if it is logged by accident.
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
    control_url: str = "http://localhost:8001"
    agent_url: str = "http://localhost:8002"
    gateway_url: str = "http://localhost:8000"

    agent_api_key: SecretStr | None = None
    agent_model: str = "gemini-3.5-flash-lite"
    agent_rpm_limit: int = 20
    agent_rpd_limit: int = 200

    usd_inr: int = 90
    platform_daily_cap_inr: int = 60

    free_tier_only: bool = True

    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None

    eval_hooks_enabled: bool = False

    admin_password: SecretStr | None = None
    judge_password: SecretStr | None = None
    session_secret: SecretStr | None = None
    mcp_admin_token: SecretStr | None = None

    def configured_providers(self) -> list[str]:
        """Return the names of the providers that have an API key."""
        providers: list[str] = []
        if self.gemini_api_key is not None:
            providers.append("gemini")
        if self.groq_api_key is not None:
            providers.append("groq")
        if self.anthropic_api_key is not None:
            providers.append("anthropic")
        if self.openrouter_api_key is not None:
            providers.append("openrouter")
        return providers

    def provider_api_key(self, provider: str) -> str | None:
        """Return a provider's raw API key, or None if it is unknown or has no key."""
        mapping = {
            "gemini": self.gemini_api_key,
            "groq": self.groq_api_key,
            "anthropic": self.anthropic_api_key,
            "openrouter": self.openrouter_api_key,
        }
        secret = mapping.get(provider)
        return secret.get_secret_value() if secret is not None else None

    @field_validator("db_statement_cache_size", mode="before")
    @classmethod
    def _empty_str_to_none_int(cls, value: object) -> object:
        """Treat ``DB_STATEMENT_CACHE_SIZE=`` (left blank in .env) as not set."""
        if value == "":
            return None
        return value

    @field_validator(
        "gemini_api_key",
        "groq_api_key",
        "anthropic_api_key",
        "openrouter_api_key",
        "admin_password",
        "judge_password",
        "session_secret",
        "mcp_admin_token",
        "agent_api_key",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none_secret(cls, value: object) -> object:
        """Treat a blank secret as not set, disabling that provider, key, or login role."""
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("agent_model", mode="before")
    @classmethod
    def _default_blank_agent_model(cls, value: object) -> object:
        """Use the default agent model ID when AGENT_MODEL is left blank in .env."""
        if isinstance(value, str) and value.strip() == "":
            return "gemini-3.5-flash-lite"
        return value

    @model_validator(mode="after")
    def _drop_paid_keys(self) -> "Settings":
        """In free-only mode, forget paid providers' keys so nothing can call them."""
        if self.free_tier_only:
            for provider in PAID_PROVIDERS:
                setattr(self, f"{provider}_api_key", None)
        return self

    def effective_statement_cache_size(self) -> int | None:
        """Return the asyncpg statement cache size, or None to use asyncpg's default.

        A pooled Neon URL returns 0. The pooler can switch database connections between
        queries, which breaks statements that were prepared on an earlier connection.
        """
        if self.db_statement_cache_size is not None:
            return self.db_statement_cache_size
        dsn = self.database_url.get_secret_value()
        if "-pooler." in dsn or "-pooler-" in dsn:
            return 0
        return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the settings, reading the environment only on the first call."""
    return Settings()
