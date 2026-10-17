"""Typed requests and results exchanged with the LLM. All model output is untrusted data."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field


def _clean_summary(value: str) -> str:
    """Normalize and bound the model's summary text.

    Args:
        value: The raw summary.

    Returns:
        The stripped summary, cut to 300 characters.

    Raises:
        ValueError: If the summary is empty.
    """
    value = " ".join(value.split())
    if not value:
        raise ValueError("empty summary")
    return value[:300]


def _clean_symptoms(values: list[str]) -> list[str]:
    """Normalize and bound the model's symptom list.

    Args:
        values: The raw phrases.

    Returns:
        Up to eight non-empty phrases of at most sixty characters each.
    """
    cleaned = [" ".join(v.split())[:60] for v in values]
    return [v for v in cleaned if v][:8]


class EnrichRequest(BaseModel):
    """Input of the enrichment call. All text must already be scrubbed.

    Attributes:
        concern: The patient's concern text.
        clarification_question: The question that was asked (second call only).
        clarification_answer: The patient's answer (second call only).
        allow_clarification: Whether the model may propose a clarification question.
    """

    concern: str
    clarification_question: str | None = None
    clarification_answer: str | None = None
    allow_clarification: bool = True


class EnrichResult(BaseModel):
    """The model's structured output for the enrichment call."""

    concern_summary: Annotated[str, AfterValidator(_clean_summary)]
    symptoms: Annotated[list[str], AfterValidator(_clean_symptoms)] = Field(default_factory=list)
    red_flag_suspected: bool = False
    confidence: Literal["low", "medium", "high"] = "medium"
    needs_clarification: bool = False
    clarification_question: str | None = None


class RerankRequest(BaseModel):
    """Input of the optional specialty re-rank call.

    Attributes:
        concern_summary: Scrubbed neutral summary.
        symptoms: Scrubbed symptom phrases.
        shortlist: ``(id, name, description)`` of the allowed specialties.
    """

    concern_summary: str
    symptoms: list[str] = Field(default_factory=list)
    shortlist: list[tuple[str, str, str]]


class RerankResult(BaseModel):
    """The model's structured output for the re-rank call."""

    ordering: list[str]
    confidence: Literal["low", "medium", "high"] = "low"
