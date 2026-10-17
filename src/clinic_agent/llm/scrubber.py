"""Best-effort removal of direct identifiers from text before it is sent to an LLM."""

from __future__ import annotations

import re

_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"\+?\d(?:[\s().-]?\d){7,}")
_DIGITS = re.compile(r"\d{6,}")


def scrub(text: str) -> str:
    """Mask links, emails, phone-like numbers and long digit runs, and defang angle brackets.

    This is best effort and does not guarantee anonymity; the form also asks patients not to type
    identifying details. Angle brackets are replaced so that patient text cannot close the
    ``<patient_text>`` delimiter used in prompts.

    Args:
        text: Patient-supplied text.

    Returns:
        The scrubbed text.
    """
    text = _URL.sub("[link]", text)
    text = _EMAIL.sub("[email]", text)
    text = _PHONE.sub("[phone]", text)
    text = _DIGITS.sub("[number]", text)
    return text.replace("<", "‹").replace(">", "›")
