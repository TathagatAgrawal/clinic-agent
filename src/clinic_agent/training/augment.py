"""Text perturbations used to augment training data and to test robustness.

Two cheap perturbations stand in for how real patients type: swapped letters (typos) and a
conversational wrapper around the concern. They keep the label of the original case.
"""

from __future__ import annotations

import random

from clinic_agent.evaluation.cases import RoutingCase

KINDS = ("typos", "filler")


def typo_variant(text: str, rng: random.Random) -> str:
    """Introduce one adjacent-letter swap in about every fourth longer word.

    Args:
        text: The concern text.
        rng: Random source.

    Returns:
        The perturbed text.
    """
    words = text.split()
    for i, word in enumerate(words):
        if len(word) > 4 and rng.random() < 0.25:
            j = rng.randrange(1, len(word) - 2)
            words[i] = word[:j] + word[j + 1] + word[j] + word[j + 2 :]
    return " ".join(words)


def perturb(cases: list[RoutingCase], kind: str, seed: int = 0) -> list[RoutingCase]:
    """Create perturbed copies of cases.

    Args:
        cases: The cases.
        kind: ``typos`` (letter swaps) or ``filler`` (a conversational prefix and lower-casing).
        seed: Random seed.

    Returns:
        New cases with the same labels and altered concern text.

    Raises:
        ValueError: If the kind is unknown.
    """
    rng = random.Random(seed)
    if kind == "typos":
        return [c.model_copy(update={"concern": typo_variant(c.concern, rng)}) for c in cases]
    if kind == "filler":
        return [
            c.model_copy(update={"concern": "hi, " + c.concern.lower() + " - can you help?"})
            for c in cases
        ]
    raise ValueError(f"Unknown perturbation {kind!r}")
