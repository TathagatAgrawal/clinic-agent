"""The provider-agnostic LLM client protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from clinic_agent.llm.prompts import Prompt
from clinic_agent.llm.schemas import EnrichRequest, EnrichResult, RerankRequest, RerankResult


class LLMUnavailable(Exception):
    """The LLM could not produce a usable result; callers fall back to the patient's own text.

    Attributes:
        reason: Short machine-readable reason, for example ``budget`` or ``timeout``.
        attempted: Whether a request was actually sent to the provider.
    """

    def __init__(self, reason: str, *, attempted: bool = False) -> None:
        """Create the error.

        Args:
            reason: Short machine-readable reason.
            attempted: Whether a request was sent to the provider.
        """
        super().__init__(reason)
        self.reason = reason
        self.attempted = attempted


@dataclass
class LLMOutput[T]:
    """A validated model result with provenance.

    Attributes:
        value: The validated result.
        model: The model that produced it.
    """

    value: T
    model: str


class LLMClient(Protocol):
    """What the application needs from an LLM provider. The model has no tools."""

    model_name: str

    def enrich(self, prompt: Prompt, request: EnrichRequest) -> LLMOutput[EnrichResult]:
        """Summarize and structure a patient's concern.

        Args:
            prompt: The versioned enrichment prompt.
            request: The scrubbed input.

        Returns:
            The validated result.

        Raises:
            LLMUnavailable: If no usable result could be produced.
        """
        ...

    def rerank(self, prompt: Prompt, request: RerankRequest) -> LLMOutput[RerankResult]:
        """Order an allowed specialty shortlist.

        Args:
            prompt: The versioned re-rank prompt.
            request: The scrubbed input.

        Returns:
            The validated result.

        Raises:
            LLMUnavailable: If no usable result could be produced.
        """
        ...
