"""Rule-based red-flag evaluation. Pure code: no I/O, never calls an LLM.

The engine normalizes patient text and matches clinic-approved regular expressions. It errs on the
side of escalation: negation ("no chest pain") is deliberately not interpreted, because suppressing
an escalation on a parsing guess is the dangerous failure.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from clinic_agent.config import get_clinic_config, get_settings

Disposition = Literal["routine", "review", "urgent"]
_RANK: dict[str, int] = {"routine": 0, "review": 1, "urgent": 2}


class SafetyResult(BaseModel):
    """Outcome of evaluating one piece of text.

    Attributes:
        disposition: ``routine``, ``review`` (a person must look) or ``urgent`` (emergency).
        rule_ids: Ids of every rule that matched, in file order.
        guidance_key: Key of the guidance text to show, or None for routine text.
    """

    disposition: Disposition = "routine"
    rule_ids: list[str] = Field(default_factory=list)
    guidance_key: str | None = None


@dataclass(frozen=True)
class SafetyContext:
    """Facts about the patient that some rules depend on.

    Attributes:
        age_years: The patient's age in years, if known. It is used locally and never sent to an
            LLM.
    """

    age_years: float | None = None


@dataclass(frozen=True)
class _Rule:
    """A compiled rule."""

    id: str
    disposition: Disposition
    guidance: str | None
    age_max_years: float | None
    patterns: tuple[re.Pattern[str], ...]


def normalize(text: str) -> str:
    """Normalize text for matching.

    Applies Unicode NFKC, lowercases, unifies apostrophes, collapses repeated letters ("heeelp"),
    replaces other punctuation with spaces and collapses whitespace.

    Args:
        text: Raw patient text.

    Returns:
        The normalized text.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"[^a-z0-9'\s/]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class SafetyEngine:
    """Evaluates text against the versioned red-flag rules."""

    def __init__(self, rules_path: Path | None = None) -> None:
        """Load and compile the rules.

        Args:
            rules_path: Rules file; defaults to ``config/red_flags.v1.yaml``.
        """
        path = rules_path or get_settings().config_dir / "red_flags.v1.yaml"
        with path.open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        self.version: str = data["version"]
        self.guidance: dict[str, str] = data["guidance"]
        self._rules = [
            _Rule(
                id=raw["id"],
                disposition=raw["disposition"],
                guidance=raw.get("guidance"),
                age_max_years=(raw.get("context") or {}).get("age_max_years"),
                patterns=tuple(re.compile(pattern) for pattern in raw["patterns"]),
            )
            for raw in data["rules"]
        ]
        self._by_id = {rule.id: rule for rule in self._rules}

    def evaluate(self, text: str, context: SafetyContext | None = None) -> SafetyResult:
        """Evaluate text and return the most severe disposition with all matching rule ids.

        Args:
            text: Patient-supplied text.
            context: Patient facts used by contextual rules.

        Returns:
            The safety result; ``routine`` with no rule ids when nothing matched.
        """
        context = context or SafetyContext()
        normalized = normalize(text)
        matched: list[_Rule] = []
        for rule in self._rules:
            if rule.age_max_years is not None and (
                context.age_years is None or context.age_years > rule.age_max_years
            ):
                continue
            if any(pattern.search(normalized) for pattern in rule.patterns):
                matched.append(rule)
        return self._result(matched)

    def _result(self, matched: list[_Rule]) -> SafetyResult:
        """Build a result from matched rules.

        Args:
            matched: Rules that matched, in file order.

        Returns:
            The combined result.
        """
        if not matched:
            return SafetyResult()
        top = max(matched, key=lambda rule: _RANK[rule.disposition])
        candidates = [rule for rule in matched if rule.disposition == top.disposition]
        guidance_key = next(
            (rule.guidance for rule in candidates if rule.guidance),
            "urgent_default" if top.disposition == "urgent" else "review_default",
        )
        return SafetyResult(
            disposition=top.disposition,
            rule_ids=[rule.id for rule in matched],
            guidance_key=guidance_key,
        )

    def guidance_text(self, key: str | None, disposition: str = "review") -> str:
        """Render guidance text with the clinic's emergency number.

        Args:
            key: Guidance key from a :class:`SafetyResult`, or None to use the disposition default.
            disposition: Used to pick a default when ``key`` is None.

        Returns:
            The patient-facing guidance text.
        """
        key = key or ("urgent_default" if disposition == "urgent" else "review_default")
        number = get_clinic_config().clinic.emergency_number
        return self.guidance[key].format(emergency_number=number)

    def result_for_rules(self, rule_ids: list[str], disposition: str) -> SafetyResult:
        """Rebuild a result from stored rule ids (to show guidance again later).

        Args:
            rule_ids: Stored ids of matched rules.
            disposition: The stored disposition.

        Returns:
            The reconstructed result.
        """
        matched = [self._by_id[rule_id] for rule_id in rule_ids if rule_id in self._by_id]
        return self._result(matched) if matched else SafetyResult(disposition=disposition)  # type: ignore[arg-type]


def combine(*results: SafetyResult) -> SafetyResult:
    """Combine several results, keeping the most severe disposition.

    Args:
        *results: Results to merge.

    Returns:
        A result with the highest disposition, all rule ids and the matching guidance key.
    """
    best = max(results, key=lambda result: _RANK[result.disposition], default=SafetyResult())
    rule_ids: list[str] = []
    for result in results:
        rule_ids.extend(rule_id for rule_id in result.rule_ids if rule_id not in rule_ids)
    return SafetyResult(
        disposition=best.disposition, rule_ids=rule_ids, guidance_key=best.guidance_key
    )


@lru_cache
def get_safety_engine() -> SafetyEngine:
    """Return the process-wide safety engine.

    Returns:
        The cached :class:`SafetyEngine`.
    """
    return SafetyEngine()
