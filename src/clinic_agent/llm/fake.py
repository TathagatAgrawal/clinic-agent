"""A scriptable in-memory LLM client for tests and offline development."""

from __future__ import annotations

from collections.abc import Callable

from clinic_agent.llm.base import LLMOutput
from clinic_agent.llm.prompts import Prompt
from clinic_agent.llm.schemas import EnrichRequest, EnrichResult, RerankRequest, RerankResult

EnrichHandler = Callable[[EnrichRequest], EnrichResult]


def default_enrich(request: EnrichRequest) -> EnrichResult:
    """Produce a plain result: the first 150 characters as summary, comma-split symptoms.

    Args:
        request: The enrichment request.

    Returns:
        A plausible result with no flags and no clarification.
    """
    text = (
        request.concern
        if not request.clarification_answer
        else (f"{request.concern}. {request.clarification_answer}")
    )
    symptoms = [part.strip() for part in request.concern.split(",") if part.strip()][:3]
    return EnrichResult(concern_summary=text[:150], symptoms=symptoms, confidence="high")


class FakeLLMClient:
    """Records calls and returns results from a handler (which may raise to simulate failures)."""

    model_name = "fake-model"

    def __init__(
        self,
        enrich: EnrichHandler | None = None,
        rerank: Callable[[RerankRequest], RerankResult] | None = None,
    ) -> None:
        """Create the fake.

        Args:
            enrich: Handler producing the enrichment result; defaults to :func:`default_enrich`.
            rerank: Handler producing the re-rank result.
        """
        self.enrich_handler = enrich or default_enrich
        self.rerank_handler = rerank
        self.enrich_calls: list[EnrichRequest] = []
        self.rerank_calls: list[RerankRequest] = []

    def enrich(self, prompt: Prompt, request: EnrichRequest) -> LLMOutput[EnrichResult]:
        """Return the handler's result for an enrichment request.

        Args:
            prompt: The prompt (unused).
            request: The request, which is recorded.

        Returns:
            The handler's result.
        """
        self.enrich_calls.append(request)
        return LLMOutput(self.enrich_handler(request), self.model_name)

    def rerank(self, prompt: Prompt, request: RerankRequest) -> LLMOutput[RerankResult]:
        """Return the handler's result for a re-rank request.

        Args:
            prompt: The prompt (unused).
            request: The request, which is recorded.

        Returns:
            The handler's result.

        Raises:
            NotImplementedError: If no re-rank handler was configured.
        """
        self.rerank_calls.append(request)
        if self.rerank_handler is None:
            raise NotImplementedError("no rerank handler configured")
        return LLMOutput(self.rerank_handler(request), self.model_name)
