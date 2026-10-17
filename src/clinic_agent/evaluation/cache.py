"""A throttled, caching wrapper around an LLM client for evaluation runs.

Responses are cached on disk keyed by ``(prompt hash, model, request)``, so re-running an unchanged
prompt costs no quota and comparisons are reproducible. Uncached calls are spaced out to respect a
requests-per-minute limit.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

from clinic_agent.evaluation.cases import EVAL_DIR
from clinic_agent.llm.base import LLMClient, LLMOutput
from clinic_agent.llm.prompts import Prompt
from clinic_agent.llm.schemas import EnrichRequest, EnrichResult, RerankRequest, RerankResult


class CachingClient:
    """Wraps a real client with an on-disk cache and request spacing."""

    def __init__(
        self,
        inner: LLMClient,
        *,
        rpm: int,
        cache_dir: Path | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create the wrapper.

        Args:
            inner: The real client.
            rpm: Maximum uncached requests per minute.
            cache_dir: Directory for cached responses; defaults to ``eval/cache``.
            sleep: Sleep function (replaceable in tests).
        """
        self.inner = inner
        self.model_name = inner.model_name
        self.interval = 60.0 / max(rpm, 1)
        self.cache_dir = cache_dir or EVAL_DIR / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._sleep = sleep
        self._last_call = 0.0
        self.hits = 0
        self.misses = 0

    def _key(self, prompt: Prompt, kind: str, request_json: str) -> Path:
        """Compute the cache file for a request.

        Args:
            prompt: The prompt (its content hash is part of the key).
            kind: ``enrich`` or ``rerank``.
            request_json: The serialized request.

        Returns:
            The cache file path.
        """
        raw = f"{prompt.content_hash}|{self.model_name}|{kind}|{request_json}"
        return self.cache_dir / f"{hashlib.sha256(raw.encode()).hexdigest()}.json"

    def _throttle(self) -> None:
        """Wait so that uncached requests are spaced by the configured interval."""
        wait = self._last_call + self.interval - time.monotonic()
        if wait > 0:
            self._sleep(wait)
        self._last_call = time.monotonic()

    def enrich(self, prompt: Prompt, request: EnrichRequest) -> LLMOutput[EnrichResult]:
        """Return a cached enrichment result or call the real client.

        Args:
            prompt: The enrichment prompt.
            request: The request.

        Returns:
            The result.

        Raises:
            LLMUnavailable: Propagated from the real client (failures are never cached).
        """
        path = self._key(prompt, "enrich", request.model_dump_json())
        if path.exists():
            self.hits += 1
            data = json.loads(path.read_text())
            return LLMOutput(EnrichResult.model_validate(data["value"]), data["model"])
        self.misses += 1
        self._throttle()
        output = self.inner.enrich(prompt, request)
        path.write_text(json.dumps({"model": output.model, "value": output.value.model_dump()}))
        return output

    def rerank(self, prompt: Prompt, request: RerankRequest) -> LLMOutput[RerankResult]:
        """Return a cached re-rank result or call the real client.

        Args:
            prompt: The re-rank prompt.
            request: The request.

        Returns:
            The result.

        Raises:
            LLMUnavailable: Propagated from the real client (failures are never cached).
        """
        path = self._key(prompt, "rerank", request.model_dump_json())
        if path.exists():
            self.hits += 1
            data = json.loads(path.read_text())
            return LLMOutput(RerankResult.model_validate(data["value"]), data["model"])
        self.misses += 1
        self._throttle()
        output = self.inner.rerank(prompt, request)
        path.write_text(json.dumps({"model": output.model, "value": output.value.model_dump()}))
        return output
