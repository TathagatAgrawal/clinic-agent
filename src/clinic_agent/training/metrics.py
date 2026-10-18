"""Metrics for the trained router: calibration, decisions and coverage-versus-error."""

from __future__ import annotations

import uuid
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from clinic_agent.evaluation.cases import RoutingCase, primary_label
from clinic_agent.matching.classifier import (
    choose_specialties_classifier,
    score_specialties_classifier,
)
from clinic_agent.matching.index import SpecialtyEntry

DEFAULT_CODE = "general_medicine"


def entries_from_config(rows: Sequence[dict[str, Any]]) -> list[SpecialtyEntry]:
    """Build lightweight specialty entries (no vectors) from ``specialties.yaml`` rows.

    Args:
        rows: The ``specialties`` list of the configuration file.

    Returns:
        One entry per specialty, with an empty exemplar array.
    """
    return [
        SpecialtyEntry(
            id=uuid.uuid4(),
            code=row["code"],
            name=row["name"],
            description=row.get("description", ""),
            min_age=int(row.get("min_age", 0)),
            max_age=int(row.get("max_age", 120)),
            preferred_min_age=row.get("preferred_min_age"),
            preferred_max_age=row.get("preferred_max_age"),
            is_default=bool(row.get("is_default", False)),
            exemplars=np.zeros((0, 0), dtype=np.float32),
        )
        for row in rows
    ]


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Top-label expected calibration error.

    Args:
        probs: ``(n, k)`` predicted probabilities.
        y: ``(n,)`` true class indices.
        bins: Number of equal-width confidence bins.

    Returns:
        The weighted mean gap between confidence and accuracy per bin.
    """
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(total)


def reliability_table(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    """Confidence-versus-accuracy table for a reliability diagram.

    Args:
        probs: ``(n, k)`` predicted probabilities.
        y: ``(n,)`` true class indices.
        bins: Number of equal-width confidence bins.

    Returns:
        One row per non-empty bin with ``low``, ``high``, ``count``, ``confidence``, ``accuracy``.
    """
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            rows.append(
                {
                    "low": round(float(low), 2),
                    "high": round(float(high), 2),
                    "count": int(mask.sum()),
                    "confidence": round(float(confidence[mask].mean()), 4),
                    "accuracy": round(float(correct[mask].mean()), 4),
                }
            )
    return rows


def decide(
    probs_row: np.ndarray,
    classes: Sequence[str],
    age: float,
    entries: list[SpecialtyEntry],
    *,
    p_min: float,
    delta_include: float,
) -> tuple[str, str]:
    """Apply the classifier decision rule to one probability row.

    Args:
        probs_row: Class probabilities in ``classes`` order.
        classes: Class names.
        age: Patient age in years.
        entries: The clinic's specialties.
        p_min: Minimum probability for a specialist.
        delta_include: Probability gap for including a second specialist.

    Returns:
        ``(chosen specialty code, outcome)``.
    """
    probabilities = {name: float(p) for name, p in zip(classes, probs_row, strict=True)}
    scores = score_specialties_classifier(probabilities, entries, age)
    decision = choose_specialties_classifier(
        scores,
        probabilities.get("out_of_scope", 0.0),
        p_min=p_min,
        delta_include=delta_include,
    )
    return decision.selected[0].entry.code, decision.outcome


def decision_metrics(
    cases: Sequence[RoutingCase],
    probs: np.ndarray,
    classes: Sequence[str],
    entries: list[SpecialtyEntry],
    *,
    p_min: float,
    delta_include: float,
) -> dict[str, Any]:
    """Routing metrics of the classifier decision rule on labeled cases.

    Args:
        cases: The labeled cases.
        probs: ``(n, k)`` probabilities aligned with ``cases``.
        classes: Class names.
        entries: The clinic's specialties.
        p_min: Minimum probability for a specialist.
        delta_include: Probability gap for including a second specialist.

    Returns:
        Metrics with the same names as the similarity router report (``top1_accuracy``,
        ``fallback_rate``, ``wrong_specialist_rate``), plus out-of-scope handling and per-class
        precision and recall of the final decision.
    """
    n = max(len(cases), 1)
    acceptable = wrong = fallback = 0
    oos_total = oos_to_specialist = in_scope_total = in_scope_to_gm_by_oos = 0
    confusion: Counter[str] = Counter()
    for case, row in zip(cases, probs, strict=True):
        chosen, outcome = decide(
            row, classes, case.age, entries, p_min=p_min, delta_include=delta_include
        )
        label = primary_label(case)
        is_ok = chosen in case.acceptable
        acceptable += is_ok
        fallback += outcome == "default_specialty"
        wrong += outcome != "default_specialty" and not is_ok
        confusion[f"{label} -> {chosen}"] += 1
        if label == "out_of_scope":
            oos_total += 1
            oos_to_specialist += outcome != "default_specialty"
        elif label != DEFAULT_CODE:
            in_scope_total += 1
            in_scope_to_gm_by_oos += outcome == "default_specialty"
    return {
        "cases": len(cases),
        "top1_accuracy": acceptable / n,
        "fallback_rate": fallback / n,
        "wrong_specialist_rate": wrong / n,
        "out_of_scope_to_specialist_rate": oos_to_specialist / max(oos_total, 1),
        "specialist_cases_sent_to_default_rate": in_scope_to_gm_by_oos / max(in_scope_total, 1),
        "confusion": dict(sorted(confusion.items())),
    }


def coverage_curve(
    cases: Sequence[RoutingCase],
    probs: np.ndarray,
    classes: Sequence[str],
    entries: list[SpecialtyEntry],
    *,
    delta_include: float,
    grid: Sequence[float],
) -> list[dict[str, float]]:
    """Wrong-specialist rate and coverage as ``p_min`` varies.

    Args:
        cases: The labeled cases.
        probs: ``(n, k)`` probabilities aligned with ``cases``.
        classes: Class names.
        entries: The clinic's specialties.
        delta_include: Probability gap for including a second specialist.
        grid: ``p_min`` values to try.

    Returns:
        One row per ``p_min`` with ``coverage`` (share sent to a specialist),
        ``wrong_specialist_rate`` and ``fallback_rate``.
    """
    rows = []
    for p_min in grid:
        metrics = decision_metrics(
            cases, probs, classes, entries, p_min=p_min, delta_include=delta_include
        )
        rows.append(
            {
                "p_min": round(float(p_min), 3),
                "coverage": round(1.0 - metrics["fallback_rate"], 4),
                "wrong_specialist_rate": round(metrics["wrong_specialist_rate"], 4),
                "fallback_rate": round(metrics["fallback_rate"], 4),
            }
        )
    return rows
