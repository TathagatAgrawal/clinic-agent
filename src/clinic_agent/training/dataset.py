"""Loading and validating the router dataset (train, val and test splits).

The checks guard the evaluation against leakage: a scenario family must not span splits, ids are
unique, labels are known, and no case in a later split is a near-duplicate of a training case.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from clinic_agent.evaluation.cases import SPLITS, RoutingCase, load_split, primary_label
from clinic_agent.matching.embeddings import Embedder

CLASSES = ("general_medicine", "pediatrics", "dermatology", "ent", "orthopedics", "out_of_scope")
DUPLICATE_COSINE = 0.95


@dataclass
class DatasetReport:
    """Result of validating the dataset.

    Attributes:
        sizes: Number of cases per split.
        class_counts: Per split, the number of cases per class.
        problems: Human-readable problems; empty when the dataset is valid.
        near_duplicates: ``(split_a, id_a, split_b, id_b, cosine)`` pairs above the threshold.
    """

    sizes: dict[str, int] = field(default_factory=dict)
    class_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    near_duplicates: list[tuple[str, str, str, str, float]] = field(default_factory=list)


def load_all() -> dict[str, list[RoutingCase]]:
    """Load every split.

    Returns:
        The cases of each split, keyed by split name.
    """
    return {split: load_split(split) for split in SPLITS}


def _structural_problems(splits: dict[str, list[RoutingCase]], known_codes: set[str]) -> list[str]:
    """Check labels, ids, ages and family isolation.

    Args:
        splits: The cases of each split.
        known_codes: Specialty codes that exist in the clinic configuration.

    Returns:
        The problems found.
    """
    problems = []
    seen_ids: Counter[str] = Counter()
    family_splits: dict[str, set[str]] = defaultdict(set)
    for split, cases in splits.items():
        for case in cases:
            seen_ids[case.id] += 1
            label = primary_label(case)
            if label not in CLASSES:
                problems.append(f"{case.id}: unknown label {label!r}")
            for code in case.acceptable:
                if code not in known_codes:
                    problems.append(f"{case.id}: unknown acceptable specialty {code!r}")
            if not 0 <= case.age <= 120:
                problems.append(f"{case.id}: age {case.age} out of range")
            if label == "pediatrics" and case.age >= 18:
                problems.append(f"{case.id}: pediatrics label for an adult")
            if not case.concern.strip():
                problems.append(f"{case.id}: empty concern")
            if case.family:
                family_splits[case.family].add(split)
    problems += [f"duplicate id {i}" for i, n in seen_ids.items() if n > 1]
    problems += [
        f"family {family} spans splits {sorted(found)}"
        for family, found in family_splits.items()
        if len(found) > 1
    ]
    return problems


def validate(
    splits: dict[str, list[RoutingCase]],
    embedder: Embedder | None = None,
    known_codes: set[str] | None = None,
) -> DatasetReport:
    """Validate the dataset.

    Args:
        splits: The cases of each split.
        embedder: If given, near-duplicates between splits (and within the training split) are
            searched with it.
        known_codes: Specialty codes to accept; defaults to the classes without ``out_of_scope``.

    Returns:
        The report.
    """
    codes = known_codes or {c for c in CLASSES if c != "out_of_scope"}
    report = DatasetReport(
        sizes={split: len(cases) for split, cases in splits.items()},
        class_counts={
            split: dict(Counter(primary_label(case) for case in cases))
            for split, cases in splits.items()
        },
        problems=_structural_problems(splits, codes),
    )
    if embedder is None:
        return report
    tagged = [(split, case) for split, cases in splits.items() for case in cases]
    vectors = embedder.embed_documents([case.concern.lower().strip() for _, case in tagged])
    sims = vectors @ vectors.T
    rows, cols = np.where(np.triu(sims, k=1) >= DUPLICATE_COSINE)
    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
        (split_a, a), (split_b, b) = tagged[i], tagged[j]
        if primary_label(a) != primary_label(b) or split_a != split_b or a.family != b.family:
            report.near_duplicates.append((split_a, a.id, split_b, b.id, float(sims[i, j])))
    return report
