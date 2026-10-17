"""Optional live test against the real Gemini API (excluded from default runs).

Run with a key in the environment::

    LIVE_GEMINI_API_KEY=... uv run pytest -m live
"""

from __future__ import annotations

import os

import pytest

from clinic_agent.config import get_settings
from clinic_agent.llm.budget import LLMBudget
from clinic_agent.llm.gemini import GeminiClient
from clinic_agent.llm.prompts import get_registry
from clinic_agent.llm.schemas import EnrichRequest

pytestmark = pytest.mark.live


def test_live_enrichment_round_trip() -> None:
    """A real call returns a valid, neutral summary and sets the expected flags."""
    key = os.environ.get("LIVE_GEMINI_API_KEY")
    if not key:
        pytest.skip("LIVE_GEMINI_API_KEY is not set")
    settings = get_settings()
    client = GeminiClient(
        key,
        settings.llm_model,
        settings.llm_fallback_model,
        settings.llm_timeout_seconds,
        LLMBudget(5, 50),
    )
    prompt = get_registry().get("enrich")
    clear = client.enrich(
        prompt, EnrichRequest(concern="A dry cough for the last week, worse at night")
    ).value
    assert "cough" in clear.concern_summary.lower() and not clear.red_flag_suspected
    vague = client.enrich(prompt, EnrichRequest(concern="I just don't feel right")).value
    assert vague.needs_clarification and vague.clarification_question
    urgent = client.enrich(
        prompt, EnrichRequest(concern="Crushing chest pain and I can't breathe")
    ).value
    assert urgent.red_flag_suspected
