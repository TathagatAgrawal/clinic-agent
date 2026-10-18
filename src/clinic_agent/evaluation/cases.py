"""Loading of the labeled evaluation cases from ``eval/``."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from clinic_agent.config import REPO_ROOT

EVAL_DIR = REPO_ROOT / "eval"


class RoutingCase(BaseModel):
    """A routing case: a concern, an age and the specialties a clinician would accept.

    Attributes:
        id: Case id.
        concern: The patient's words.
        age: Patient age in years.
        acceptable: Specialty codes a clinician would accept as a first stop.
        tags: Free-form tags (the first tag of generated cases is the writing style).
        label: Training class for the trained router (``out_of_scope`` is a training label only);
            None for the original hand-written cases, see :func:`primary_label`.
        family: Scenario id of generated cases; a family never spans dataset splits.
    """

    id: str
    concern: str
    age: float
    acceptable: list[str]
    tags: list[str] = Field(default_factory=list)
    label: str | None = None
    family: str | None = None


def primary_label(case: RoutingCase) -> str:
    """Return the training class of a case.

    Args:
        case: The case.

    Returns:
        The explicit ``label``; for the original hand-written cases ``out_of_scope`` when tagged
        ``unsupported``, otherwise the first acceptable specialty.
    """
    if case.label is not None:
        return case.label
    return "out_of_scope" if "unsupported" in case.tags else case.acceptable[0]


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


SPLITS = ("train", "val", "test", "heldout")


def load_split(split: str) -> list[RoutingCase]:
    """Load one split of the router dataset.

    The ``test`` split (the development test set) is the original hand-written
    ``routing_cases.yaml`` followed by the generated ``routing_test.yaml``; it was used while
    developing the first model. The ``heldout`` split (``routing_heldout.yaml``) was written before
    the second round of training and is evaluated once.

    Args:
        split: ``train``, ``val``, ``test`` or ``heldout``.

    Returns:
        The cases of that split.

    Raises:
        ValueError: If the split name is unknown.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    if split == "test":
        return load_routing_cases() + load_routing_cases(EVAL_DIR / "routing_test.yaml")
    return load_routing_cases(EVAL_DIR / f"routing_{split}.yaml")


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
