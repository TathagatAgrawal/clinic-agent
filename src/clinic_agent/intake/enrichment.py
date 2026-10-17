"""Turns the patient's text into a neutral summary and symptom phrases.

The optional LLM enrichment (summary, symptom phrases, red-flag hint, optional clarification
question) is wrapped by :func:`enrich_or_raw`, which falls back to the raw path (the patient's own
words, truncated) on any failure, so the intake never depends on the LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

import structlog

from clinic_agent.llm import get_llm_client
from clinic_agent.llm.base import LLMClient, LLMUnavailable
from clinic_agent.llm.prompts import get_registry
from clinic_agent.llm.schemas import EnrichRequest
from clinic_agent.llm.scrubber import scrub

log = structlog.get_logger(__name__)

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


_UNACCEPTABLE_SUMMARY = re.compile(
    r"\b(diagnos\w*|you have|you may have|you might have|likely|probably|consistent with|"
    r"suggests|you should|i recommend)\b",
    re.IGNORECASE,
)


def summary_is_acceptable(summary: str) -> bool:
    """Reject model summaries that read like a diagnosis or advice.

    Args:
        summary: The model's summary.

    Returns:
        True if the summary contains no diagnosis or advice wording.
    """
    return not _UNACCEPTABLE_SUMMARY.search(summary)


def enrich_or_raw(
    concern: str,
    *,
    clarification_question: str | None = None,
    clarification_answer: str | None = None,
    allow_clarification: bool = True,
    client: LLMClient | None = None,
) -> Enrichment:
    """Derive the summary with the LLM when available, otherwise from the patient's own words.

    Any failure (disabled, over budget, timeout, invalid output, an unacceptable summary) returns
    the raw path, so the intake always continues.

    Args:
        concern: The concern text as typed.
        clarification_question: The question that was asked, for the second call.
        clarification_answer: The patient's answer, for the second call.
        allow_clarification: Whether the model may propose a clarification question.
        client: LLM client override; defaults to the shared one.

    Returns:
        The enrichment, with ``llm_calls`` counting requests actually sent to the provider.
    """
    raw = raw_enrichment(concern, clarification_answer)
    client = client or get_llm_client()
    if client is None:
        return raw
    prompt = get_registry().get("enrich")
    request = EnrichRequest(
        concern=scrub(concern),
        clarification_question=clarification_question,
        clarification_answer=scrub(clarification_answer) if clarification_answer else None,
        allow_clarification=allow_clarification,
    )
    try:
        output = client.enrich(prompt, request)
    except LLMUnavailable as error:
        log.warning("llm.fallback", reason=error.reason)
        raw.llm_calls = 1 if error.attempted else 0
        return raw
    except Exception:  # the LLM is optional: nothing it does may break the intake
        log.exception("llm.unexpected_error")
        raw.llm_calls = 1
        return raw
    result = output.value
    if not summary_is_acceptable(result.concern_summary):
        log.warning("llm.fallback", reason="unacceptable_summary")
        raw.llm_calls = 1
        return raw
    return Enrichment(
        summary=result.concern_summary,
        symptoms=result.symptoms,
        source="llm",
        confidence=result.confidence,
        red_flag_hint=result.red_flag_suspected,
        needs_clarification=result.needs_clarification and allow_clarification,
        clarification_question=result.clarification_question if allow_clarification else None,
        llm_calls=1,
        prompt_ref=prompt.ref,
        prompt_hash=prompt.content_hash,
        model=output.model,
    )
