"""LLM layer: provider-agnostic client protocol, Gemini implementation, prompts and guards."""

from __future__ import annotations

from clinic_agent.config import get_settings
from clinic_agent.llm.base import LLMClient

_client: LLMClient | None = None
_override = False


def get_llm_client() -> LLMClient | None:
    """Return the shared LLM client, or None when the LLM is disabled or unconfigured.

    Returns:
        A Gemini client when ``LLM_ENABLED`` is on and an API key is set, a test override if one
        was installed, otherwise None (callers then use the patient's own text).
    """
    global _client
    if _override:
        return _client
    if _client is None and get_settings().llm_available:
        from clinic_agent.llm.gemini import GeminiClient

        _client = GeminiClient.from_settings()
    return _client


def set_llm_client(client: LLMClient | None) -> None:
    """Install a client for tests; ``None`` forces the zero-LLM path.

    Args:
        client: The client to use (for example a fake), or None for no LLM.
    """
    global _client, _override
    _client, _override = client, True


def reset_llm_client() -> None:
    """Remove any override so the client is derived from settings again."""
    global _client, _override
    _client, _override = None, False
