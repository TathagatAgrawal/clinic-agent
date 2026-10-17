"""Optional LLM re-rank of the eligible specialty shortlist (disabled by default).

The model may only reorder specialties that already passed the hard filters, and only when the
embedding result is ambiguous. Its output is a closed ordering of ids plus a confidence level;
anything invalid, low-confidence or failed leaves the embedding decision untouched. Both rankings
are recorded so the stage can be evaluated against the embedding-only baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import structlog

from clinic_agent.config import RerankPolicy, SpecialtyThresholds
from clinic_agent.llm.base import LLMClient, LLMUnavailable
from clinic_agent.llm.prompts import PromptRegistry, get_registry
from clinic_agent.llm.schemas import RerankRequest
from clinic_agent.llm.scrubber import scrub
from clinic_agent.matching.specialty import SpecialtyDecision, SpecialtyScore

log = structlog.get_logger(__name__)
CONFIDENCE_ORDER = {"low": 0, "medium": 1, "high": 2}


@dataclass
class RerankInfo:
    """What happened in a re-rank attempt, stored on the routing decision.

    Attributes:
        used: Whether the model's choice replaced the embedding decision.
        reason: ``applied``, or why it was not used (``invalid_ids``, ``low_confidence``, ...).
        embedding_ranking: Shortlist codes in embedding-score order.
        ranking: The model's ordering of the shortlist codes (empty if it failed).
        confidence: The model's confidence, if it answered.
        model: The model name, if it answered.
        prompt: ``name@version`` of the prompt used.
        prompt_hash: Content hash of the prompt used.
    """

    used: bool
    reason: str
    embedding_ranking: list[str] = field(default_factory=list)
    ranking: list[str] = field(default_factory=list)
    confidence: str | None = None
    model: str | None = None
    prompt: str | None = None
    prompt_hash: str | None = None

    def to_json(self) -> dict[str, Any]:
        """Serialize for the ``routing_decision.rerank`` column.

        Returns:
            A JSON-compatible dictionary.
        """
        return {
            "used": self.used,
            "reason": self.reason,
            "embedding_ranking": self.embedding_ranking,
            "ranking": self.ranking,
            "confidence": self.confidence,
            "model": self.model,
            "prompt": self.prompt,
            "prompt_hash": self.prompt_hash,
        }


def is_ambiguous(
    scores: list[SpecialtyScore], thresholds: SpecialtyThresholds, rerank: RerankPolicy
) -> bool:
    """Decide whether the embedding result is ambiguous enough to justify a re-rank call.

    Ambiguous means the two best eligible specialties are closer than the configured margin, or the
    best specialist's score lies between the low and high confidence thresholds.

    Args:
        scores: Specialty scores.
        thresholds: Specialty thresholds.
        rerank: Re-rank settings.

    Returns:
        True if a re-rank should be attempted.
    """
    eligible = sorted((s for s in scores if s.eligible), key=lambda s: s.boosted, reverse=True)
    if len(eligible) < 2:
        return False
    if eligible[0].boosted - eligible[1].boosted < rerank.ambiguity_margin:
        return True
    specialists = [s for s in eligible if not s.entry.is_default]
    best = specialists[0] if specialists else None
    return best is not None and thresholds.tau_low <= best.boosted < thresholds.tau_high


def maybe_rerank(
    scores: list[SpecialtyScore],
    decision: SpecialtyDecision,
    *,
    thresholds: SpecialtyThresholds,
    rerank_policy: RerankPolicy,
    concern_summary: str,
    symptoms: list[str],
    client: LLMClient | None,
    registry: PromptRegistry | None = None,
) -> tuple[SpecialtyDecision, RerankInfo | None]:
    """Optionally replace the embedding decision with the model's choice among the shortlist.

    Args:
        scores: Specialty scores.
        decision: The embedding-only decision.
        thresholds: Specialty thresholds.
        rerank_policy: Re-rank settings (the stage runs only when ``enabled``).
        concern_summary: Neutral summary of the concern (scrubbed here before sending).
        symptoms: Symptom phrases (scrubbed here before sending).
        client: The LLM client, or None when the LLM is unavailable.
        registry: Prompt registry override.

    Returns:
        The decision to use (possibly changed) and a record of the attempt, or None if no attempt
        was made (stage disabled, no client, or the result is not ambiguous).
    """
    if not rerank_policy.enabled or client is None:
        return decision, None
    if not is_ambiguous(scores, thresholds, rerank_policy):
        return decision, None

    eligible = sorted((s for s in scores if s.eligible), key=lambda s: s.boosted, reverse=True)
    shortlist = eligible[: rerank_policy.max_shortlist]
    default = next((s for s in eligible if s.entry.is_default), None)
    if default is not None and default not in shortlist:
        shortlist = [*shortlist[:-1], default]
    by_code = {s.entry.code: s for s in shortlist}
    info = RerankInfo(used=False, reason="not_attempted", embedding_ranking=list(by_code))

    prompt = (registry or get_registry()).get("rerank")
    info.prompt, info.prompt_hash = prompt.ref, prompt.content_hash
    request = RerankRequest(
        concern_summary=scrub(concern_summary),
        symptoms=[scrub(s) for s in symptoms],
        shortlist=[(s.entry.code, s.entry.name, s.entry.description) for s in shortlist],
    )
    try:
        output = client.rerank(prompt, request)
    except LLMUnavailable as error:
        log.warning("rerank.unavailable", reason=error.reason)
        info.reason = f"unavailable:{error.reason}"
        return decision, info
    except NotImplementedError:
        info.reason = "unavailable:not_implemented"
        return decision, info
    result = output.value
    info.model, info.confidence, info.ranking = output.model, result.confidence, result.ordering
    if (
        not result.ordering
        or len(set(result.ordering)) != len(result.ordering)
        or any(code not in by_code for code in result.ordering)
    ):
        info.reason = "invalid_ids"
        return decision, info
    if CONFIDENCE_ORDER[result.confidence] < CONFIDENCE_ORDER[rerank_policy.min_confidence]:
        info.reason = "low_confidence"
        return decision, info

    chosen = by_code[result.ordering[0]]
    info.used, info.reason = True, "applied"
    if chosen.entry.is_default:
        return SpecialtyDecision([chosen], "default_specialty", ["RERANKED_TO_DEFAULT"]), info
    return SpecialtyDecision([chosen], "matched_reranked", ["RERANKED_SPECIALTY"]), info
