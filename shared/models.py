"""Loads the provider and model catalog from ``shared/models.yaml``.

Used by ``gateway/app.py``, ``gateway/router.py``, ``gateway/pipeline.py``, and
``gateway/guardrails/topics.py`` to look up prices, quality ranks, timeouts, and adapter
protocols. Missing required fields fail immediately at load time rather than mid-request.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

MODELS_YAML_PATH = Path(__file__).resolve().parent / "models.yaml"


@dataclass(frozen=True)
class ProviderConfig:
    """How to reach one LLM provider.

    ``protocol`` selects the adapter: ``openai_compat`` or ``anthropic_messages``.
    """

    name: str
    protocol: str
    base_url: str
    api_key_env: str
    api_version: str | None = None
    first_token_timeout_s: float = 10.0


@dataclass(frozen=True)
class ModelConfig:
    """One model's price, quality and speed, used to choose between models.

    Attributes:
        input_usd_per_1m: Price in US dollars per million input tokens.
        output_usd_per_1m: Price in US dollars per million output tokens.
        quality_rank: Higher is better.
        default_ttft_ms: Expected time to first token, before we have measurements.
        best_only: True for expensive models that ``cheapest`` should avoid.
        extra_params: Extra fields added to every request sent to this model.
    """

    id: str
    provider: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    quality_rank: int
    default_ttft_ms: int
    best_only: bool = False
    extra_params: dict[str, Any] = field(default_factory=dict)

    @property
    def cheapest_score(self) -> float:
        """Single number for comparing prices; lower is cheaper.

        Input counts three times because chat requests usually read more than they write.
        """
        return 3.0 * self.input_usd_per_1m + self.output_usd_per_1m


class ModelRegistry:
    """All providers and models, with fast lookup by name."""

    def __init__(
        self,
        providers: dict[str, ProviderConfig],
        models: list[ModelConfig],
    ) -> None:
        """Store the providers and models, and index the models by ID."""
        self.providers = providers
        self.models = models
        self._by_id: dict[str, ModelConfig] = {m.id: m for m in models}

    def get_model(self, model_id: str) -> ModelConfig | None:
        """Return the model with this ID, or None if it is unknown."""
        return self._by_id.get(model_id)

    def get_provider(self, provider_name: str) -> ProviderConfig | None:
        """Return the provider with this name, or None if it is unknown."""
        return self.providers.get(provider_name)

    def cheapest_for_providers(self, available_providers: set[str]) -> ModelConfig | None:
        """Return the cheapest model among the given providers, or None if there is none.

        Models marked ``best_only`` are used only when nothing else is available.
        """
        candidates = [
            m for m in self.models if m.provider in available_providers and not m.best_only
        ]
        if not candidates:
            candidates = [m for m in self.models if m.provider in available_providers]
        if not candidates:
            return None
        return min(candidates, key=lambda m: m.cheapest_score)


def load_model_registry(path: Path = MODELS_YAML_PATH) -> ModelRegistry:
    """Read a models YAML file and build a registry from it.

    A missing required field raises KeyError, so a bad file fails at startup and not
    in the middle of a request.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    providers: dict[str, ProviderConfig] = {}
    for name, cfg in raw.get("providers", {}).items():
        providers[name] = ProviderConfig(
            name=name,
            protocol=cfg["protocol"],
            base_url=cfg["base_url"],
            api_key_env=cfg["api_key_env"],
            api_version=cfg.get("api_version"),
            first_token_timeout_s=float(cfg.get("first_token_timeout_s", 10.0)),
        )

    models: list[ModelConfig] = []
    for item in raw.get("models", []):
        models.append(
            ModelConfig(
                id=item["id"],
                provider=item["provider"],
                input_usd_per_1m=float(item["input_usd_per_1m"]),
                output_usd_per_1m=float(item["output_usd_per_1m"]),
                quality_rank=int(item["quality_rank"]),
                default_ttft_ms=int(item["default_ttft_ms"]),
                best_only=bool(item.get("best_only", False)),
                extra_params=dict(item.get("extra_params") or {}),
            )
        )

    return ModelRegistry(providers=providers, models=models)


@lru_cache(maxsize=1)
def get_model_registry() -> ModelRegistry:
    """Return the default registry, reading the file only on the first call."""
    return load_model_registry()
