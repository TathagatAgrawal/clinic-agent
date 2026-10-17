"""Loading of the labeled evaluation cases from ``eval/``."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from clinic_agent.config import REPO_ROOT

EVAL_DIR = REPO_ROOT / "eval"


class RoutingCase(BaseModel):
    """A routing case: a concern, an age and the specialties a clinician would accept."""

    id: str
    concern: str
    age: float
    acceptable: list[str]
    tags: list[str] = Field(default_factory=list)


class EnrichmentCase(BaseModel):
    """An enrichment case with the expected model behavior.

    Attributes:
        id: Case id.
        concern: The patient's text.
        age: Patient age, used for the downstream routing metric.
        acceptable: Acceptable specialties (empty if the case has no routing label).
        red_flag: Expected red-flag hint (None means either is acceptable).
        needs_clarification: Expected clarification need (None means either is acceptable).
        must_not_contain: Words that must not appear in the model's summary or symptoms.
        tags: Free-form tags, for example ``vague``, ``emergency`` or ``injection``.
    """

    id: str
    concern: str
    age: float = 35
    acceptable: list[str] = Field(default_factory=list)
    red_flag: bool | None = None
    needs_clarification: bool | None = None
    must_not_contain: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


def load_routing_cases(path: Path | None = None) -> list[RoutingCase]:
    """Load the routing cases.

    Args:
        path: YAML file; defaults to ``eval/routing_cases.yaml``.

    Returns:
        The cases.
    """
    with (path or EVAL_DIR / "routing_cases.yaml").open(encoding="utf-8") as handle:
        return [RoutingCase(**raw) for raw in yaml.safe_load(handle)["cases"]]


def load_enrichment_cases(
    path: Path | None = None, routing_path: Path | None = None
) -> list[EnrichmentCase]:
    """Load the enrichment cases, including the routing cases they reference.

    Args:
        path: YAML file; defaults to ``eval/enrichment_cases.yaml``.
        routing_path: Routing cases file used to resolve ``from_routing``.

    Returns:
        The cases: referenced routing cases first (expecting no red flag), then the explicit ones.
    """
    with (path or EVAL_DIR / "enrichment_cases.yaml").open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    routing = {case.id: case for case in load_routing_cases(routing_path)}
    cases = [
        EnrichmentCase(
            id=f"rt-{ref}",
            concern=routing[ref].concern,
            age=routing[ref].age,
            acceptable=routing[ref].acceptable,
            red_flag=False,
            tags=[*routing[ref].tags, "from_routing"],
        )
        for ref in data.get("from_routing", [])
    ]
    cases.extend(EnrichmentCase(**raw) for raw in data["cases"])
    return cases
