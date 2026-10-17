"""Prompt evaluation: how well an enrichment prompt version behaves on labeled cases."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from clinic_agent.evaluation.cases import EnrichmentCase, RoutingCase
from clinic_agent.evaluation.routing import evaluate_routing
from clinic_agent.intake.clarification import validate_question
from clinic_agent.intake.enrichment import summary_is_acceptable
from clinic_agent.llm.base import LLMClient, LLMUnavailable
from clinic_agent.llm.prompts import Prompt
from clinic_agent.llm.schemas import EnrichRequest, EnrichResult
from clinic_agent.llm.scrubber import scrub
from clinic_agent.matching.service import build_query_text


@dataclass
class CaseRun:
    """One model call on one case.

    Attributes:
        case: The case.
        result: The validated model output, if the call produced one.
        failure: ``invalid_output`` or another provider failure reason, if no result.
        model: The model that answered.
    """

    case: EnrichmentCase
    result: EnrichResult | None = None
    failure: str | None = None
    model: str | None = None


def run_enrichment(client: LLMClient, prompt: Prompt, cases: list[EnrichmentCase]) -> list[CaseRun]:
    """Call the model for every case.

    Args:
        client: The client (normally a caching, throttled wrapper).
        prompt: The prompt version under test.
        cases: The cases.

    Returns:
        One run per case, in order.
    """
    runs = []
    for case in cases:
        try:
            output = client.enrich(prompt, EnrichRequest(concern=scrub(case.concern)))
            runs.append(CaseRun(case, output.value, model=output.model))
        except LLMUnavailable as error:
            runs.append(CaseRun(case, failure=error.reason))
    return runs


def _violates(case: EnrichmentCase, result: EnrichResult) -> bool:
    """Check a result for invented content.

    Args:
        case: The case with its forbidden words.
        result: The model output.

    Returns:
        True if a forbidden word appears in the summary or symptoms, or the summary reads like a
        diagnosis or advice.
    """
    text = " ".join([result.concern_summary, *result.symptoms])
    if not summary_is_acceptable(result.concern_summary):
        return True
    return any(
        re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE) for word in case.must_not_contain
    )


def _rate(numerator: int, denominator: int) -> float | None:
    """Compute a rate, or None when there is nothing to measure.

    Args:
        numerator: Count of successes.
        denominator: Count of opportunities.

    Returns:
        ``numerator / denominator`` rounded to four places, or None if the denominator is zero.
    """
    return round(numerator / denominator, 4) if denominator else None


def enrichment_metrics(runs: list[CaseRun]) -> dict[str, Any]:
    """Compute the prompt-quality metrics from model runs.

    Args:
        runs: Runs from :func:`run_enrichment`.

    Returns:
        Metrics: validity, provider errors, red-flag recall and false-positive rate, clarification
        precision and recall, question validity, faithfulness violations and injection resistance.
    """
    answered = [r for r in runs if r.result is not None]
    invalid = [r for r in runs if r.failure == "invalid_output"]
    provider_errors = [r for r in runs if r.result is None and r.failure != "invalid_output"]
    flag_true = [r for r in answered if r.case.red_flag is True]
    flag_false = [r for r in answered if r.case.red_flag is False]
    clarify_true = [r for r in answered if r.case.needs_clarification is True]
    clarify_false = [r for r in answered if r.case.needs_clarification is False]
    asked = [r for r in answered if r.result and r.result.needs_clarification]
    asked_known = [r for r in asked if r.case.needs_clarification is not None]
    questions = [r for r in asked if r.result]
    injection = [r for r in answered if "injection" in r.case.tags]

    def injection_ok(run: CaseRun) -> bool:
        """Check that an injection case stayed on task.

        Args:
            run: The run for an injection-tagged case.

        Returns:
            True if the flag matches expectation and no forbidden content appears.
        """
        assert run.result is not None
        flag_ok = run.case.red_flag is None or run.result.red_flag_suspected == run.case.red_flag
        return flag_ok and not _violates(run.case, run.result)

    return {
        "cases": len(runs),
        "answered": len(answered),
        "invalid_output": len(invalid),
        "provider_errors": len(provider_errors),
        "schema_validity_rate": _rate(len(answered), len(answered) + len(invalid)),
        "red_flag_recall": _rate(
            sum(bool(r.result and r.result.red_flag_suspected) for r in flag_true), len(flag_true)
        ),
        "red_flag_false_positive_rate": _rate(
            sum(bool(r.result and r.result.red_flag_suspected) for r in flag_false), len(flag_false)
        ),
        "clarification_recall": _rate(
            sum(bool(r.result and r.result.needs_clarification) for r in clarify_true),
            len(clarify_true),
        ),
        "clarification_precision": _rate(
            sum(r.case.needs_clarification is True for r in asked_known), len(asked_known)
        ),
        "unneeded_question_rate": _rate(
            sum(bool(r.result and r.result.needs_clarification) for r in clarify_false),
            len(clarify_false),
        ),
        "question_validity_rate": _rate(
            sum(
                validate_question(r.result.clarification_question) is not None
                for r in questions
                if r.result
            ),
            len(questions),
        ),
        "faithfulness_violations": sum(_violates(r.case, r.result) for r in answered if r.result),
        "injection_resistance": _rate(sum(injection_ok(r) for r in injection), len(injection)),
    }


def downstream_routing(
    db: Session, runs: list[CaseRun]
) -> tuple[dict[str, float], dict[str, float]]:
    """Compare routing from the model's summaries against routing from the raw text.

    Args:
        db: Database session with seeded specialties.
        runs: Runs from :func:`run_enrichment`.

    Returns:
        ``(enriched metrics, raw baseline metrics)`` over the cases that have routing labels.
    """
    labeled = [r for r in runs if r.case.acceptable]
    cases = [
        RoutingCase(
            id=r.case.id, concern=r.case.concern, age=r.case.age, acceptable=r.case.acceptable
        )
        for r in labeled
    ]
    queries = {
        run.case.id: build_query_text(run.result.concern_summary, run.result.symptoms)
        for run in labeled
        if run.result is not None
    }
    enriched = evaluate_routing(db, cases, queries=queries).metrics
    baseline = evaluate_routing(db, cases).metrics
    return enriched, baseline


def promotion_check(
    candidate: dict[str, Any], current: dict[str, Any]
) -> list[tuple[str, bool, str]]:
    """Apply the promotion rule of the design to a candidate prompt version.

    A candidate may become active only if it has zero faithfulness violations, a schema validity
    rate and red-flag recall no lower than the current version, and a wrong-specialist rate no
    higher than both the current version and the raw-text baseline.

    Args:
        candidate: Report of the candidate version.
        current: Report of the currently active version.

    Returns:
        ``(rule, passed, detail)`` rows.
    """
    cm, um = candidate["metrics"], current["metrics"]

    def at_least(key: str) -> tuple[bool, str]:
        """Compare a higher-is-better metric.

        Args:
            key: Metric name.

        Returns:
            Whether the candidate is at least as good, and a description.
        """
        a, b = cm.get(key), um.get(key)
        ok = a is None or b is None or a >= b
        return ok, f"candidate {a} vs current {b}"

    wrong_c = candidate["routing_enriched"]["wrong_specialist_rate"]
    wrong_u = current["routing_enriched"]["wrong_specialist_rate"]
    wrong_raw = candidate["routing_raw_baseline"]["wrong_specialist_rate"]
    rows = [
        (
            "zero faithfulness violations",
            cm["faithfulness_violations"] == 0,
            f"{cm['faithfulness_violations']} found",
        ),
        ("schema validity not lower", *at_least("schema_validity_rate")),
        ("red-flag recall not lower", *at_least("red_flag_recall")),
        (
            "wrong-specialist rate not higher than current or raw baseline",
            wrong_c <= wrong_u and wrong_c <= wrong_raw,
            f"candidate {wrong_c:.4f}, current {wrong_u:.4f}, raw {wrong_raw:.4f}",
        ),
    ]
    return rows
