"""Turns the patient's text into a neutral summary and symptom phrases.

Phase 4 provides only the raw path (the patient's own words, truncated). The optional LLM
enrichment plugs into :func:`enrich_or_raw` later and falls back to the raw path on any failure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

SUMMARY_MAX_CHARS = 300


@dataclass
class Enrichment:
    """The derived view of a concern.

    Attributes:
        summary: Neutral one-paragraph restatement, or the patient's own words on the raw path.
        symptoms: Short symptom phrases (empty on the raw path).
        source: ``llm`` or ``raw``.
        confidence: Extraction confidence for LLM results, else None.
        red_flag_hint: Whether the LLM suspected an emergency (escalate-only).
        needs_clarification: Whether the LLM thinks the text is too vague to route.
        clarification_question: The LLM's proposed question, if any (validated by the caller).
        llm_calls: Number of LLM calls made.
        prompt_ref: ``name@version`` of the prompt used, if any.
        prompt_hash: Content hash of the prompt used, if any.
        model: Model name used, if any.
    """

    summary: str
    symptoms: list[str] = field(default_factory=list)
    source: Literal["llm", "raw"] = "raw"
    confidence: Literal["low", "medium", "high"] | None = None
    red_flag_hint: bool = False
    needs_clarification: bool = False
    clarification_question: str | None = None
    llm_calls: int = 0
    prompt_ref: str | None = None
    prompt_hash: str | None = None
    model: str | None = None


def truncate_at_sentence(text: str, limit: int = SUMMARY_MAX_CHARS) -> str:
    """Shorten text to at most ``limit`` characters, preferring a sentence or word boundary.

    Args:
        text: The text to shorten.
        limit: Maximum length of the result.

    Returns:
        The whitespace-normalized text, cut at the last sentence end, else the last word boundary.
    """
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    sentence_end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if sentence_end >= limit // 2:
        return cut[: sentence_end + 1]
    space = cut.rfind(" ")
    return (cut[:space] if space > 0 else cut).rstrip(",;:") + "…"


def raw_enrichment(concern: str, clarification_answer: str | None = None) -> Enrichment:
    """Build the enrichment from the patient's own words only.

    Args:
        concern: The concern text as typed.
        clarification_answer: The patient's answer to the clarification question, if any.

    Returns:
        A ``raw`` enrichment whose summary is the (truncated) combined text.
    """
    combined = (
        concern if not clarification_answer else f"{concern.rstrip('. ')}. {clarification_answer}"
    )
    return Enrichment(summary=truncate_at_sentence(combined))


def enrich_or_raw(concern: str, clarification_answer: str | None = None) -> Enrichment:
    """Derive the summary, using the LLM when available and the raw path otherwise.

    Args:
        concern: The concern text as typed.
        clarification_answer: The patient's answer to the clarification question, if any.

    Returns:
        The enrichment; currently always the raw path.
    """
    return raw_enrichment(concern, clarification_answer)
