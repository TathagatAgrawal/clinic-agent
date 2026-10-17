"""Routing evaluation: how often the matcher picks an acceptable specialty.

The key number to minimize is the wrong-specialist rate: cases where a specialist was chosen but a
clinician would not accept that choice. Falling back to General Medicine is safe and is reported
separately as the fallback rate.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import product
from typing import Any

from sqlalchemy.orm import Session

from clinic_agent.config import RerankPolicy, SpecialtyThresholds, get_routing_policy
from clinic_agent.evaluation.cases import RoutingCase
from clinic_agent.llm.base import LLMClient
from clinic_agent.matching.embeddings import get_embedder
from clinic_agent.matching.index import get_index
from clinic_agent.matching.rerank import maybe_rerank
from clinic_agent.matching.specialty import (
    SpecialtyScore,
    choose_specialties,
    score_specialties,
)


@dataclass
class CaseResult:
    """The outcome for one case.

    Attributes:
        case_id: The case id.
        chosen: Code of the chosen specialty.
        outcome: ``matched``, ``matched_reranked`` or ``default_specialty``.
        acceptable: Whether the chosen specialty is acceptable.
        top2_hit: Whether an acceptable specialty is among the two best-scoring ones.
        wrong_specialist: Whether a specialist was chosen that is not acceptable.
        reranked: Whether the re-rank stage changed the result.
        best_scores: The three best specialties by score, for inspection.
    """

    case_id: str
    chosen: str
    outcome: str
    acceptable: bool
    top2_hit: bool
    wrong_specialist: bool
    reranked: bool = False
    best_scores: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class RoutingReport:
    """Aggregate routing metrics and per-case results.

    Attributes:
        metrics: Rates over all cases.
        confusion: Counts of ``expected -> chosen`` specialty pairs.
        results: Per-case results.
    """

    metrics: dict[str, float]
    confusion: dict[str, int]
    results: list[CaseResult]


def _score_cases(
    db: Session, queries: list[tuple[RoutingCase, str]]
) -> list[tuple[RoutingCase, str, list[SpecialtyScore]]]:
    """Embed every query and score it against the specialties.

    Args:
        db: Database session with seeded specialties.
        queries: ``(case, query text)`` pairs.

    Returns:
        ``(case, query text, specialty scores)`` triples.
    """
    index = get_index(db)
    embedder = get_embedder()
    thresholds = get_routing_policy().specialty
    return [
        (
            case,
            text,
            score_specialties(embedder.embed_query(text), index.specialties, case.age, thresholds),
        )
        for case, text in queries
    ]


def _summarize(results: list[CaseResult], cases: list[RoutingCase]) -> RoutingReport:
    """Aggregate case results into metrics.

    Args:
        results: Per-case results.
        cases: The cases, aligned with ``results``.

    Returns:
        The report.
    """
    n = max(len(results), 1)
    metrics = {
        "cases": float(len(results)),
        "top1_accuracy": sum(r.acceptable for r in results) / n,
        "top2_accuracy": sum(r.top2_hit for r in results) / n,
        "fallback_rate": sum(r.outcome == "default_specialty" for r in results) / n,
        "wrong_specialist_rate": sum(r.wrong_specialist for r in results) / n,
        "reranked_rate": sum(r.reranked for r in results) / n,
    }
    confusion = Counter(
        f"{case.acceptable[0]} -> {result.chosen}"
        for case, result in zip(cases, results, strict=True)
    )
    return RoutingReport(metrics, dict(sorted(confusion.items())), results)


def decide_cases(
    scored: list[tuple[RoutingCase, str, list[SpecialtyScore]]],
    thresholds: SpecialtyThresholds,
    *,
    rerank_policy: RerankPolicy | None = None,
    client: LLMClient | None = None,
) -> RoutingReport:
    """Apply the specialty decision (and optionally the re-rank stage) to scored cases.

    Args:
        scored: Output of :func:`_score_cases`.
        thresholds: The thresholds to apply.
        rerank_policy: If given with ``enabled``, the re-rank stage runs for ambiguous cases.
        client: The LLM client for the re-rank stage.

    Returns:
        The routing report.
    """
    results = []
    for case, text, scores in scored:
        decision = choose_specialties(scores, thresholds)
        reranked = False
        if rerank_policy is not None:
            decision, info = maybe_rerank(
                scores,
                decision,
                thresholds=thresholds,
                rerank_policy=rerank_policy,
                concern_summary=text,
                symptoms=[],
                client=client,
            )
            reranked = bool(info and info.used)
        chosen = decision.selected[0].entry.code
        acceptable = chosen in case.acceptable
        eligible = sorted((s for s in scores if s.eligible), key=lambda s: s.boosted, reverse=True)
        results.append(
            CaseResult(
                case_id=case.id,
                chosen=chosen,
                outcome=decision.outcome,
                acceptable=acceptable,
                top2_hit=any(s.entry.code in case.acceptable for s in eligible[:2]),
                wrong_specialist=decision.outcome != "default_specialty" and not acceptable,
                reranked=reranked,
                best_scores=[(s.entry.code, round(s.boosted, 3)) for s in eligible[:3]],
            )
        )
    return _summarize(results, [case for case, _, _ in scored])


def evaluate_routing(
    db: Session,
    cases: list[RoutingCase],
    *,
    queries: dict[str, str] | None = None,
    thresholds: SpecialtyThresholds | None = None,
    rerank_policy: RerankPolicy | None = None,
    client: LLMClient | None = None,
) -> RoutingReport:
    """Evaluate specialty routing on labeled cases.

    Args:
        db: Database session with seeded specialties.
        cases: The cases.
        queries: Optional per-case query text overriding the raw concern (used to evaluate
            enriched summaries).
        thresholds: Thresholds to use; defaults to the active routing policy.
        rerank_policy: Enables the re-rank stage when ``enabled``.
        client: LLM client for the re-rank stage.

    Returns:
        The routing report.
    """
    thresholds = thresholds or get_routing_policy().specialty
    texts = [(case, (queries or {}).get(case.id, case.concern)) for case in cases]
    return decide_cases(
        _score_cases(db, texts), thresholds, rerank_policy=rerank_policy, client=client
    )


def sweep_thresholds(db: Session, cases: list[RoutingCase]) -> list[dict[str, Any]]:
    """Try a grid of ``tau_high`` and ``margin_over_default`` values on the cases.

    Scores are computed once; only the decision rule changes. Use the result to see how sensitive
    the metrics are, not to auto-tune: a small hand-labeled set is easy to overfit.

    Args:
        db: Database session with seeded specialties.
        cases: The cases.

    Returns:
        Rows sorted by wrong-specialist rate, then fallback rate, then accuracy.
    """
    base = get_routing_policy().specialty
    scored = _score_cases(db, [(case, case.concern) for case in cases])
    rows = []
    for tau_high, margin in product(
        (0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70), (0.0, 0.02, 0.04, 0.06)
    ):
        thresholds = base.model_copy(update={"tau_high": tau_high, "margin_over_default": margin})
        metrics = decide_cases(scored, thresholds).metrics
        rows.append({"tau_high": tau_high, "margin": margin, **metrics})
    rows.sort(key=lambda r: (r["wrong_specialist_rate"], r["fallback_rate"], -r["top1_accuracy"]))
    return rows
