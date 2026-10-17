"""Gemini API client (free tier) behind the :class:`LLMClient` protocol.

The model gets no tools. Output is requested as JSON matching a Pydantic schema and is validated
again here; anything unusable becomes :class:`LLMUnavailable` so callers fall back to the patient's
own text. Calls are limited by the in-process budget, retried once on transient errors, and moved
to the lighter fallback model when the primary model is rate limited.
"""

from __future__ import annotations

import random
import time
from typing import TypeVar

import structlog
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from clinic_agent.config import get_settings
from clinic_agent.llm.base import LLMOutput, LLMUnavailable
from clinic_agent.llm.budget import LLMBudget, get_budget
from clinic_agent.llm.prompts import Prompt
from clinic_agent.llm.schemas import EnrichRequest, EnrichResult, RerankRequest, RerankResult

log = structlog.get_logger(__name__)
S = TypeVar("S", bound=BaseModel)


class GeminiClient:
    """Calls the Gemini API with structured JSON output."""

    def __init__(
        self,
        api_key: str,
        model: str,
        fallback_model: str | None,
        timeout_seconds: float,
        budget: LLMBudget,
    ) -> None:
        """Create the client.

        Args:
            api_key: Gemini API key.
            model: Primary model name.
            fallback_model: Lighter model used when the primary is rate limited, if any.
            timeout_seconds: Per-request timeout.
            budget: Request budget guard.
        """
        self.model_name = model
        self.fallback_model = fallback_model
        self.timeout_seconds = timeout_seconds
        self.budget = budget
        self._client = genai.Client(api_key=api_key)

    @classmethod
    def from_settings(cls) -> GeminiClient:
        """Build a client from application settings.

        Returns:
            A configured :class:`GeminiClient`.
        """
        settings = get_settings()
        return cls(
            api_key=settings.gemini_api_key,
            model=settings.llm_model,
            fallback_model=settings.llm_fallback_model,
            timeout_seconds=settings.llm_timeout_seconds,
            budget=get_budget(),
        )

    def _call(self, model: str, prompt: Prompt, user_text: str, schema: type[S]) -> S:
        """Send one request and validate the response.

        Args:
            model: The model to call.
            prompt: The prompt (system text and parameters).
            user_text: The rendered user message.
            schema: The response schema class.

        Returns:
            The validated result.

        Raises:
            LLMUnavailable: If the response is empty or does not satisfy the schema.
            errors.APIError: On provider errors (handled by the caller).
        """
        config = types.GenerateContentConfig(
            system_instruction=prompt.system,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=prompt.model_params.get("temperature", 0),
            http_options=types.HttpOptions(timeout=int(self.timeout_seconds * 1000)),
        )
        response = self._client.models.generate_content(
            model=model, contents=user_text, config=config
        )
        try:
            if isinstance(response.parsed, schema):
                return response.parsed
            if not response.text:
                raise LLMUnavailable("empty_response", attempted=True)
            return schema.model_validate_json(response.text)
        except (ValidationError, ValueError) as error:
            raise LLMUnavailable("invalid_output", attempted=True) from error

    def _generate(self, prompt: Prompt, user_text: str, schema: type[S]) -> LLMOutput[S]:
        """Run a request with budget checks, one transient retry and model fallback.

        Args:
            prompt: The prompt.
            user_text: The rendered user message.
            schema: The response schema class.

        Returns:
            The validated result and the model that produced it.

        Raises:
            LLMUnavailable: If no usable result could be produced.
        """
        models = [self.model_name]
        if self.fallback_model and self.fallback_model != self.model_name:
            models.append(self.fallback_model)
        attempted = False
        reason = "error"
        for model in models:
            for attempt in range(2):
                if not self.budget.try_acquire():
                    raise LLMUnavailable("budget", attempted=attempted)
                attempted = True
                try:
                    return LLMOutput(self._call(model, prompt, user_text, schema), model)
                except LLMUnavailable:
                    raise
                except errors.APIError as error:
                    code = error.code or 0
                    reason = f"api_{code}"
                    if code in (404, 429):
                        break  # model retired or rate limited: try the fallback model
                    if 500 <= code < 600 and attempt == 0:
                        time.sleep(0.5 + random.random())
                        continue
                    if code and code < 500:
                        raise LLMUnavailable(reason, attempted=True) from error
                except Exception as error:  # network failure or timeout
                    reason = "network"
                    log.warning("llm.request_failed", error=type(error).__name__, model=model)
                    if attempt == 0:
                        time.sleep(0.5 + random.random())
                        continue
                break
        raise LLMUnavailable(reason, attempted=attempted)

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
        block = ""
        if request.clarification_question and request.clarification_answer:
            block = (
                f"<clarification_question>{request.clarification_question}</clarification_question>\n"
                f"<clarification_answer>{request.clarification_answer}</clarification_answer>"
            )
        text = prompt.render(
            clarification_allowed="yes" if request.allow_clarification else "no",
            concern=request.concern,
            clarification_block=block,
        )
        return self._generate(prompt, text, EnrichResult)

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
        shortlist = "\n".join(f"- {sid}: {name} ({desc})" for sid, name, desc in request.shortlist)
        text = prompt.render(
            concern_summary=request.concern_summary,
            symptoms=", ".join(request.symptoms) or "none listed",
            shortlist=shortlist,
        )
        return self._generate(prompt, text, RerankResult)
