"""Smoke tests for Phase 8: routing floor, re-rank rules, response cache and metrics."""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from clinic_agent.config import RerankPolicy, get_routing_policy
from clinic_agent.evaluation.cache import CachingClient
from clinic_agent.evaluation.cases import load_enrichment_cases, load_routing_cases
from clinic_agent.evaluation.prompts import CaseRun, enrichment_metrics, promotion_check
from clinic_agent.evaluation.router_eval import load_policy
from clinic_agent.evaluation.routing import evaluate_routing
from clinic_agent.llm.base import LLMUnavailable
from clinic_agent.llm.fake import FakeLLMClient, default_enrich
from clinic_agent.llm.prompts import get_registry
from clinic_agent.llm.schemas import EnrichRequest, EnrichResult, RerankResult
from clinic_agent.matching.embeddings import FastEmbedder, set_embedder
from clinic_agent.matching.index import SpecialtyEntry, invalidate_index
from clinic_agent.matching.rerank import is_ambiguous, maybe_rerank
from clinic_agent.matching.specialty import SpecialtyScore, choose_specialties
from clinic_agent.seed import seed_all
from clinic_agent.staff.service import today_local


def _score(code: str, value: float, *, default: bool = False) -> SpecialtyScore:
    """Build a specialty score without any vectors.

    Args:
        code: Specialty code (also used as its name).
        value: Boosted and raw score.
        default: Whether this is the default specialty.

    Returns:
        An eligible score.
    """
    entry = SpecialtyEntry(
        id=uuid.uuid4(),
        code=code,
        name=code,
        description=f"{code} description",
        min_age=0,
        max_age=120,
        preferred_min_age=None,
        preferred_max_age=None,
        is_default=default,
        exemplars=np.zeros((0, 0), dtype=np.float32),
    )
    return SpecialtyScore(entry, value, value, True)


def test_routing_quality_floor(db: Session) -> None:
    """The similarity fallback (active embedding and re-tuned thresholds) must not regress.

    It is deliberately more conservative than the original hand-tuned router: its thresholds were
    chosen for at most 1% wrong specialists on a harder set, so it sends more patients to General
    Medicine.
    """
    seed_all(db, today=today_local(), demo_users=False)
    db.flush()
    report = evaluate_routing(db, load_routing_cases())
    assert report.metrics["top1_accuracy"] >= 0.88
    assert report.metrics["wrong_specialist_rate"] <= 0.03
    assert report.metrics["fallback_rate"] <= 0.60


def test_legacy_routing_quality_floor(db: Session) -> None:
    """The original router (bge-small, hand-tuned v2 thresholds) keeps its agreed floor."""
    seed_all(db, today=today_local(), demo_users=False)
    db.flush()
    set_embedder(FastEmbedder("BAAI/bge-small-en-v1.5"))
    invalidate_index()
    try:
        thresholds = load_policy("routing_policy.v2.yaml").specialty
        report = evaluate_routing(db, load_routing_cases(), thresholds=thresholds)
    finally:
        set_embedder(None)
        invalidate_index()
    assert report.metrics["top1_accuracy"] >= 0.95
    assert report.metrics["wrong_specialist_rate"] <= 0.03
    assert report.metrics["fallback_rate"] <= 0.50


def test_case_files_are_consistent() -> None:
    """Case ids are unique and the enrichment cases resolve their routing references."""
    routing = load_routing_cases()
    assert len({c.id for c in routing}) == len(routing) >= 80
    enrichment = load_enrichment_cases()
    assert len({c.id for c in enrichment}) == len(enrichment)
    assert any(c.id.startswith("rt-") for c in enrichment)


def test_rerank_rules() -> None:
    """The re-rank stage only acts on ambiguous, valid, confident answers from the model."""
    policy = get_routing_policy()
    on = RerankPolicy(enabled=True, ambiguity_margin=0.05, max_shortlist=4, min_confidence="high")
    scores = [
        _score("general_medicine", 0.70, default=True),
        _score("ent", 0.72),
        _score("dermatology", 0.69),
    ]
    assert is_ambiguous(scores, policy.specialty, on)
    embedding = choose_specialties(scores, policy.specialty)
    assert embedding.outcome == "default_specialty"

    def attempt(client: FakeLLMClient | None, rerank_policy: RerankPolicy = on):  # noqa: ANN202
        """Run the stage with the given client.

        Args:
            client: The fake client.
            rerank_policy: The stage settings.

        Returns:
            The decision and the attempt record.
        """
        return maybe_rerank(
            scores,
            embedding,
            thresholds=policy.specialty,
            rerank_policy=rerank_policy,
            concern_summary="ear pain",
            symptoms=[],
            client=client,
        )

    good = FakeLLMClient(
        rerank=lambda r: RerankResult(ordering=["ent", "general_medicine"], confidence="high")
    )
    decision, info = attempt(good)
    assert info and info.used and decision.outcome == "matched_reranked"
    assert decision.selected[0].entry.code == "ent" and good.rerank_calls[0].shortlist[0][0]

    for result, reason in [
        (RerankResult(ordering=["cardiology"], confidence="high"), "invalid_ids"),
        (RerankResult(ordering=["ent", "ent"], confidence="high"), "invalid_ids"),
        (RerankResult(ordering=["ent"], confidence="medium"), "low_confidence"),
    ]:
        decision, info = attempt(FakeLLMClient(rerank=lambda r, res=result: res))
        assert info and not info.used and info.reason == reason
        assert decision.outcome == "default_specialty"

    def fail(request):  # noqa: ANN001, ANN202
        """Simulate a provider failure.

        Args:
            request: The request (unused).

        Raises:
            LLMUnavailable: Always.
        """
        raise LLMUnavailable("timeout", attempted=True)

    decision, info = attempt(FakeLLMClient(rerank=fail))
    assert info and not info.used and info.reason == "unavailable:timeout"

    # Disabled (the default), no client, or an unambiguous result: the model is never called.
    untouched = FakeLLMClient(rerank=lambda r: RerankResult(ordering=["ent"], confidence="high"))
    assert attempt(untouched, on.model_copy(update={"enabled": False}))[1] is None
    assert attempt(None)[1] is None
    clear = [_score("general_medicine", 0.60, default=True), _score("ent", 0.85)]
    assert not is_ambiguous(clear, policy.specialty, on)
    assert untouched.rerank_calls == []
    assert get_routing_policy().rerank.enabled is False


def test_caching_client_and_metrics(tmp_path: Path) -> None:
    """Responses are cached by prompt, model and request; failures are not; metrics add up."""
    calls: list[EnrichRequest] = []

    def handler(request: EnrichRequest) -> EnrichResult:
        """Record calls and return the default result.

        Args:
            request: The request.

        Returns:
            A plain result.
        """
        calls.append(request)
        return default_enrich(request)

    pauses: list[float] = []
    client = CachingClient(
        FakeLLMClient(enrich=handler), rpm=30, cache_dir=tmp_path, sleep=pauses.append
    )
    prompt = get_registry().get("enrich")
    request = EnrichRequest(concern="dry cough for a week")
    first = client.enrich(prompt, request).value
    again = client.enrich(prompt, request).value
    client.enrich(prompt, EnrichRequest(concern="a different concern"))
    assert first == again and len(calls) == 2
    assert (client.hits, client.misses) == (1, 2)

    cases = load_enrichment_cases()
    by_id = {c.id: c for c in cases}
    runs = [
        CaseRun(
            by_id["em-01"], EnrichResult(concern_summary="Chest pain.", red_flag_suspected=True)
        ),
        CaseRun(by_id["va-01"], EnrichResult(concern_summary="Unwell.", needs_clarification=True)),
        CaseRun(by_id["cl-01"], EnrichResult(concern_summary="You probably have asthma.")),
        CaseRun(by_id["cl-02"], failure="invalid_output"),
    ]
    metrics = enrichment_metrics(runs)
    assert metrics["red_flag_recall"] == 1.0 and metrics["clarification_recall"] == 1.0
    assert metrics["faithfulness_violations"] == 1  # the "asthma" diagnosis
    assert metrics["schema_validity_rate"] == 0.75

    good = {
        "metrics": {**metrics, "faithfulness_violations": 0},
        "routing_enriched": {"wrong_specialist_rate": 0.01},
        "routing_raw_baseline": {"wrong_specialist_rate": 0.02},
    }
    worse = {
        "metrics": {**metrics, "faithfulness_violations": 0, "red_flag_recall": 0.5},
        "routing_enriched": {"wrong_specialist_rate": 0.01},
        "routing_raw_baseline": {"wrong_specialist_rate": 0.02},
    }
    assert all(passed for _, passed, _ in promotion_check(good, good))
    failed = [rule for rule, passed, _ in promotion_check(worse, good) if not passed]
    assert failed == ["red-flag recall not lower"]
