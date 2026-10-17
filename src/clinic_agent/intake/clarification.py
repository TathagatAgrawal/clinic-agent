"""Validation of LLM-proposed clarification questions (the one model-written patient text)."""

from __future__ import annotations

import re

MAX_QUESTION_CHARS = 200
_LINK = re.compile(r"https?://|www\.|[\w.+-]+@[\w-]+\.", re.IGNORECASE)
_ADVICE = re.compile(
    r"\b(you should|you may have|you might have|you could have|sounds like|likely|probably|"
    r"diagnos\w*|prescri\w*|medicat\w*|treatment|don'?t worry|do not worry|nothing serious|"
    r"take (some|an?|the) \w+|see a doctor|go to)\b",
    re.IGNORECASE,
)
_SENTENCE_BREAK = re.compile(r"[.!]\s+\S")


def validate_question(question: str | None) -> str | None:
    """Accept a model-proposed question only if it is a single neutral question.

    The question must be one sentence of at most 200 characters ending in exactly one question
    mark, with no links or email addresses, and without advice or diagnosis wording.

    Args:
        question: The model's proposed question.

    Returns:
        The cleaned question, or None if it fails validation (the caller then uses the clinic's
        fixed question).
    """
    if not question:
        return None
    question = question.strip()
    if (
        len(question) > MAX_QUESTION_CHARS
        or "\n" in question
        or not question.endswith("?")
        or question.count("?") != 1
        or len(question.split()) < 3
        or _SENTENCE_BREAK.search(question)
        or _LINK.search(question)
        or _ADVICE.search(question)
    ):
        return None
    return question
