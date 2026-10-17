"""Command implementations behind ``eval-routing`` and ``eval-prompts``."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from typing import Any

from sqlalchemy import func, select

from clinic_agent.config import get_routing_policy, get_settings
from clinic_agent.db.engine import get_session_factory
from clinic_agent.db.models import Specialty
from clinic_agent.evaluation.cache import CachingClient
from clinic_agent.evaluation.cases import load_enrichment_cases, load_routing_cases
from clinic_agent.evaluation.prompts import (
    downstream_routing,
    enrichment_metrics,
    promotion_check,
    run_enrichment,
)
from clinic_agent.evaluation.report import format_metrics, save_report
from clinic_agent.evaluation.routing import RoutingReport, evaluate_routing, sweep_thresholds
from clinic_agent.llm.budget import LLMBudget
from clinic_agent.llm.gemini import GeminiClient
from clinic_agent.llm.prompts import get_registry


def _caching_client(model: str | None, rpm: int) -> CachingClient:
    """Build a throttled, caching Gemini client for evaluation.

    Args:
        model: Model override; defaults to the configured primary model.
        rpm: Uncached requests per minute.

    Returns:
        The wrapped client (no fallback model, so results are attributable to one model).

    Raises:
        SystemExit: If no API key is configured.
    """
    settings = get_settings()
    if not settings.gemini_api_key:
        raise SystemExit("GEMINI_API_KEY is not set; this evaluation needs the live LLM.")
    inner = GeminiClient(
        settings.gemini_api_key,
        model or settings.llm_model,
        None,
        settings.llm_timeout_seconds,
        LLMBudget(10_000, 10_000),
    )
    return CachingClient(inner, rpm=rpm)


def _routing_payload(report: RoutingReport) -> dict[str, Any]:
    """Convert a routing report to a JSON-compatible dictionary.

    Args:
        report: The report.

    Returns:
        Metrics, confusion counts and compact per-case results.
    """
    return {
        "metrics": {k: round(v, 4) for k, v in report.metrics.items()},
        "confusion": report.confusion,
        "results": [asdict(r) for r in report.results],
    }


def _print_misses(report: RoutingReport, limit: int = 12) -> None:
    """Print the cases where routing was not acceptable.

    Args:
        report: The report.
        limit: Maximum number of cases to show.
    """
    misses = [r for r in report.results if not r.acceptable]
    print(f"\nNot acceptable ({len(misses)}):")
    for result in misses[:limit]:
        scores = ", ".join(f"{code} {score}" for code, score in result.best_scores)
        flag = "WRONG SPECIALIST" if result.wrong_specialist else "fallback"
        print(f"  {result.case_id:8} chose {result.chosen:17} {flag:17} [{scores}]")


def run_routing_eval(args: argparse.Namespace) -> int:
    """Evaluate routing on the labeled cases, optionally with the re-rank stage or a sweep.

    Args:
        args: Parsed arguments (``rerank``, ``sweep``, ``rpm``, ``model``).

    Returns:
        ``0`` on success, ``1`` if the database has no specialties.
    """
    cases = load_routing_cases()
    with get_session_factory()() as db:
        if not db.scalar(select(func.count()).select_from(Specialty)):
            print("No specialties found. Run `clinic-agent seed` first.")
            return 1
        if args.sweep:
            print("tau_high margin  top1   fallback wrong")
            for row in sweep_thresholds(db, cases)[:12]:
                print(
                    f"{row['tau_high']:.2f}     {row['margin']:.2f}   {row['top1_accuracy']:.2f}   "
                    f"{row['fallback_rate']:.2f}     {row['wrong_specialist_rate']:.3f}"
                )
            return 0
        baseline = evaluate_routing(db, cases)
        policy_version = get_routing_policy().version
        print(
            format_metrics(
                f"Embedding-only routing ({len(cases)} cases, policy {policy_version})",
                baseline.metrics,
            )
        )
        _print_misses(baseline)
        payload: dict[str, Any] = {"embedding_only": _routing_payload(baseline)}
        name = f"routing-embedding-only-{get_routing_policy().version}"
        if args.rerank:
            client = _caching_client(args.model, args.rpm)
            policy = get_routing_policy().rerank.model_copy(update={"enabled": True})
            reranked = evaluate_routing(db, cases, rerank_policy=policy, client=client)
            print("\n" + format_metrics("With LLM re-rank", reranked.metrics))
            print(
                f"  (cache hits {client.hits}, live calls {client.misses}, "
                f"model {client.model_name})"
            )
            payload["rerank"] = _routing_payload(reranked)
            payload["model"] = client.model_name
            name = f"routing-rerank-{get_routing_policy().version}"
            better = (
                reranked.metrics["wrong_specialist_rate"]
                < baseline.metrics["wrong_specialist_rate"]
                and reranked.metrics["fallback_rate"] <= baseline.metrics["fallback_rate"]
            )
            print("\nRe-rank adoption gate:", "PASS" if better else "NOT MET (keep it disabled)")
    print(f"\nReport saved to {save_report(name, payload)}")
    return 0


def run_prompt_eval(args: argparse.Namespace) -> int:
    """Evaluate one or more versions of the enrichment prompt on the labeled cases.

    Args:
        args: Parsed arguments (``prompt``, ``versions``, ``model``, ``rpm``, ``limit``).

    Returns:
        ``0`` on success, ``1`` on a usage problem.
    """
    if args.prompt != "enrich":
        print("Only the enrich prompt is evaluated here; use eval-routing --rerank for rerank.")
        return 1
    cases = load_enrichment_cases()
    if args.limit:
        cases = cases[: args.limit]
    client = _caching_client(args.model, args.rpm)
    registry = get_registry()
    reports: dict[str, dict[str, Any]] = {}
    with get_session_factory()() as db:
        if not db.scalar(select(func.count()).select_from(Specialty)):
            print("No specialties found. Run `clinic-agent seed` first.")
            return 1
        for version in args.versions.split(","):
            prompt = registry.get(args.prompt, version.strip())
            print(f"\n== {prompt.ref} ({prompt.content_hash[:10]}) on {client.model_name}")
            runs = run_enrichment(client, prompt, cases)
            enriched, raw = downstream_routing(db, runs)
            metrics = enrichment_metrics(runs)
            print(format_metrics("Prompt metrics", metrics))
            print(format_metrics("Routing from this prompt's summaries", enriched))
            print(format_metrics("Routing from the raw text (baseline)", raw))
            reports[version.strip()] = {
                "prompt": prompt.ref,
                "prompt_hash": prompt.content_hash,
                "model": client.model_name,
                "metrics": metrics,
                "routing_enriched": {k: round(v, 4) for k, v in enriched.items()},
                "routing_raw_baseline": {k: round(v, 4) for k, v in raw.items()},
                "cases": [
                    {
                        "id": run.case.id,
                        "failure": run.failure,
                        "red_flag": run.result.red_flag_suspected if run.result else None,
                        "needs_clarification": run.result.needs_clarification
                        if run.result
                        else None,
                        "summary": run.result.concern_summary if run.result else None,
                        "symptoms": run.result.symptoms if run.result else None,
                    }
                    for run in runs
                ],
            }
    print(f"\n(cache hits {client.hits}, live calls {client.misses})")
    versions = list(reports)
    if len(versions) >= 2:
        print(f"\nPromotion check: {versions[-1]} vs {versions[0]}")
        for rule, passed, detail in promotion_check(reports[versions[-1]], reports[versions[0]]):
            print(f"  {'PASS' if passed else 'FAIL'}  {rule}: {detail}")
    path = save_report(f"{args.prompt}-{'+'.join(versions)}-{client.model_name}", reports)
    print(f"\nReport saved to {path}")
    return 0
