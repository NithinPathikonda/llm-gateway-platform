"""Embedding client for the semantic cache.

Calls the configured OpenAI-compatible ``/embeddings`` endpoint (by default Gemini's
``gemini-embedding-2`` at 768 dimensions) through the gateway's shared ``httpx.AsyncClient``.
Every question is sent with the configured task prefix so similarity scores stay aligned.

Repeated failures trip a short in-process cooldown so an embedding outage does not add
latency to every cache lookup. Neither the input text nor the API key is ever logged.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable
from typing import Any

import httpx

from shared.config import Settings
from shared.models import ModelRegistry

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_TIMEOUT_S = 1.5
DEFAULT_FAILURE_THRESHOLD = 3
DEFAULT_COOLDOWN_S = 30.0


class EmbeddingError(Exception):
    """Raised when an embedding request fails, times out, or returns an invalid vector."""


class EmbeddingClient:
    """Thin async client for an OpenAI-compatible ``/embeddings`` endpoint.

    Reuses the gateway's shared ``httpx.AsyncClient`` and guards against prolonged
    upstream outages with an in-process cooldown after consecutive failures.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        http_client: httpx.AsyncClient,
        model: str = "gemini-embedding-2",
        dimensions: int = 768,
        query_prefix: str = "task: sentence similarity | query: ",
        l2_normalized: bool = True,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        """Configure the embedding client.

        Args:
            base_url: Provider base URL ending with or without a trailing slash.
            api_key: Bearer token for the embedding provider. Never logged.
            http_client: Shared ``httpx.AsyncClient`` instance.
            model: Embedding model ID configured in ``shared/models.yaml``.
            dimensions: Expected vector dimensionality.
            query_prefix: Exact instruction prefix prepended to every input string.
            l2_normalized: True when the provider already returns unit-length vectors.
            failure_threshold: Consecutive failures before entering cooldown.
            cooldown_s: Seconds to skip calls after reaching ``failure_threshold``.
            clock_fn: Monotonic clock callable, overrideable in unit tests.
        """
        self._url = f"{base_url.rstrip('/')}/embeddings"
        self._api_key = api_key
        self._http = http_client
        self.model = model
        self.dimensions = dimensions
        self.query_prefix = query_prefix
        self.l2_normalized = l2_normalized
        self._failure_threshold = max(1, failure_threshold)
        self._cooldown_s = max(0.0, cooldown_s)
        self._clock_fn = clock_fn
        self._consecutive_failures = 0
        self._cooldown_until = 0.0

    @property
    def in_cooldown(self) -> bool:
        """Return True while the client is temporarily paused after repeated failures."""
        return self._clock_fn() < self._cooldown_until

    def _record_success(self) -> None:
        """Reset the failure counter after a successful embedding call."""
        self._consecutive_failures = 0
        self._cooldown_until = 0.0

    def _record_failure(self, reason: str) -> None:
        """Track a failed call and enter cooldown once failures reach the threshold."""
        self._consecutive_failures += 1
        if self._consecutive_failures >= self._failure_threshold:
            self._cooldown_until = self._clock_fn() + self._cooldown_s
            logger.warning(
                "Embedding client entering %.0fs cooldown after %d consecutive failures (%s)",
                self._cooldown_s,
                self._consecutive_failures,
                reason,
            )
        else:
            logger.warning("Embedding call failed (%s)", reason)

    def _validate_vector(self, raw: Any) -> list[float]:
        """Validate dimensionality and finite values, normalizing only if required."""
        if not isinstance(raw, list) or len(raw) != self.dimensions:
            raise EmbeddingError("Unexpected embedding vector dimensions.")

        vec: list[float] = []
        norm_sq = 0.0
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise EmbeddingError("Embedding vector contains non-numeric value.")
            val = float(item)
            if not math.isfinite(val):
                raise EmbeddingError("Embedding vector contains non-finite value.")
            vec.append(val)
            norm_sq += val * val

        if norm_sq <= 0.0:
            raise EmbeddingError("Embedding vector has zero norm.")

        if not self.l2_normalized:
            norm = math.sqrt(norm_sq)
            return [v / norm for v in vec]
        return vec

    async def embed_batch(
        self,
        texts: list[str],
        *,
        timeout_s: float = DEFAULT_EMBEDDING_TIMEOUT_S,
    ) -> list[list[float]]:
        """Embed one or more texts in a single API call, returning vectors in input order.

        Raises:
            EmbeddingError: If the client is in cooldown, the call fails/times out,
                or the response does not contain valid vectors for every input.
        """
        if not texts:
            return []
        if self.in_cooldown:
            raise EmbeddingError("Embedding client is in cooldown.")

        prefixed = [f"{self.query_prefix}{t}" for t in texts]
        payload: dict[str, Any] = {
            "model": self.model,
            "input": prefixed[0] if len(prefixed) == 1 else prefixed,
            "dimensions": self.dimensions,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        req_timeout = httpx.Timeout(
            connect=min(3.0, timeout_s),
            read=timeout_s,
            write=min(5.0, timeout_s),
            pool=min(2.0, timeout_s),
        )

        try:
            async with asyncio.timeout(timeout_s):
                resp = await self._http.post(
                    self._url,
                    json=payload,
                    headers=headers,
                    timeout=req_timeout,
                )
        except TimeoutError as exc:
            self._record_failure("timeout")
            raise EmbeddingError("Embedding request timed out.") from exc
        except httpx.HTTPError as exc:
            self._record_failure(type(exc).__name__)
            raise EmbeddingError("Embedding HTTP request failed.") from exc

        if resp.status_code != 200:
            self._record_failure(f"HTTP {resp.status_code}")
            raise EmbeddingError(f"Embedding endpoint returned HTTP {resp.status_code}.")

        try:
            body = resp.json()
        except ValueError as exc:
            self._record_failure("invalid JSON")
            raise EmbeddingError("Embedding response was not valid JSON.") from exc

        items = body.get("data") if isinstance(body, dict) else None
        if not isinstance(items, list) or len(items) != len(texts):
            self._record_failure("invalid data shape")
            raise EmbeddingError("Embedding response missing expected vectors.")

        # Preserve caller order even if the upstream returns items out of index order.
        ordered = sorted(
            items,
            key=lambda entry: entry.get("index", 0) if isinstance(entry, dict) else 0,
        )
        try:
            vectors = [
                self._validate_vector(entry.get("embedding") if isinstance(entry, dict) else None)
                for entry in ordered
            ]
        except EmbeddingError as exc:
            self._record_failure(str(exc))
            raise

        self._record_success()
        return vectors

    async def embed(
        self,
        text: str,
        *,
        timeout_s: float = DEFAULT_EMBEDDING_TIMEOUT_S,
    ) -> list[float]:
        """Embed a single question string and return its unit vector."""
        vectors = await self.embed_batch([text], timeout_s=timeout_s)
        return vectors[0]


def build_embedding_client(
    settings: Settings,
    registry: ModelRegistry,
    http_client: httpx.AsyncClient,
) -> EmbeddingClient | None:
    """Create the configured ``EmbeddingClient``, or return None if unconfigured.

    Returning None when the embedding provider has no API key lets the gateway still
    serve exact-match Redis hits and normal uncached traffic without failing startup.
    """
    emb_cfg = registry.embeddings
    if emb_cfg is None:
        return None
    prov_cfg = registry.get_provider(emb_cfg.provider)
    if prov_cfg is None:
        return None
    api_key = settings.provider_api_key(emb_cfg.provider)
    if not api_key:
        return None
    return EmbeddingClient(
        base_url=prov_cfg.base_url,
        api_key=api_key,
        http_client=http_client,
        model=emb_cfg.model,
        dimensions=emb_cfg.dimensions,
        query_prefix=emb_cfg.query_prefix,
        l2_normalized=emb_cfg.l2_normalized,
    )
