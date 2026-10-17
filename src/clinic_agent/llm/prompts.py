"""Versioned prompt files: loading, rendering, hashing and the active-version registry.

Prompts live in ``prompts/<name>/<version>.yaml``. A released file is immutable: its SHA-256 is
recorded in ``prompts/HASHES.txt`` and checked by tests and by ``clinic-agent prompts-check``. To
change a prompt, add a new version file and point ``config/prompts.yaml`` at it after evaluating it.
"""

from __future__ import annotations

import hashlib
import string
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from clinic_agent.config import get_settings

HASHES_FILE = "HASHES.txt"


class PromptError(ValueError):
    """A prompt file is missing, malformed or does not match its recorded hash."""


@dataclass(frozen=True)
class Prompt:
    """One immutable, versioned prompt.

    Attributes:
        name: Prompt name, for example ``enrich``.
        version: Version label, for example ``v1``.
        schema_name: Name of the response schema the output must satisfy.
        model_params: Generation parameters (for example ``temperature``).
        system: The system instruction.
        user_template: The user message template with ``{placeholders}``.
        changelog: Why this version exists.
        content_hash: SHA-256 of the file's bytes.
    """

    name: str
    version: str
    schema_name: str
    model_params: dict[str, Any]
    system: str
    user_template: str
    changelog: str
    content_hash: str

    @property
    def ref(self) -> str:
        """Return the ``name@version`` reference stored with every LLM-derived record.

        Returns:
            For example ``enrich@v1``.
        """
        return f"{self.name}@{self.version}"

    @property
    def placeholders(self) -> set[str]:
        """List the placeholder names used by the user template.

        Returns:
            The set of field names.
        """
        return {field for _, field, _, _ in string.Formatter().parse(self.user_template) if field}

    def render(self, **fields: str) -> str:
        """Fill the user template.

        Args:
            **fields: Values for every placeholder; they must already be scrubbed and bounded.

        Returns:
            The user message.

        Raises:
            PromptError: If the fields do not match the template's placeholders exactly.
        """
        if set(fields) != self.placeholders:
            raise PromptError(
                f"{self.ref} expects {sorted(self.placeholders)}, got {sorted(fields)}"
            )
        return self.user_template.format_map(fields).strip()


def load_prompt(path: Path) -> Prompt:
    """Load and validate a prompt file.

    Args:
        path: The YAML file.

    Returns:
        The prompt.

    Raises:
        PromptError: If required keys are missing or the name/version disagree with the path.
    """
    raw_bytes = path.read_bytes()
    data = yaml.safe_load(raw_bytes)
    try:
        prompt = Prompt(
            name=data["name"],
            version=data["version"],
            schema_name=data["schema"],
            model_params=data.get("model_params") or {},
            system=data["system"],
            user_template=data["user_template"],
            changelog=data.get("changelog", ""),
            content_hash=hashlib.sha256(raw_bytes).hexdigest(),
        )
    except (KeyError, TypeError) as error:
        raise PromptError(f"{path}: invalid prompt file ({error})") from error
    if path.parent.name != prompt.name or path.stem != prompt.version:
        raise PromptError(f"{path}: name/version do not match the file location")
    return prompt


def read_hashes(prompts_dir: Path) -> dict[str, str]:
    """Read the recorded hashes of released prompt files.

    Args:
        prompts_dir: The prompts directory.

    Returns:
        A mapping from ``name/version.yaml`` to the recorded SHA-256.
    """
    path = prompts_dir / HASHES_FILE
    if not path.exists():
        return {}
    pairs = (line.split() for line in path.read_text().splitlines() if line.strip())
    return {pair[0]: pair[1] for pair in pairs}


def check_prompts(prompts_dir: Path, *, record_new: bool = False) -> list[str]:
    """Validate every prompt file against the recorded hashes.

    Existing hashes are never modified; ``record_new`` only appends entries for new files.

    Args:
        prompts_dir: The prompts directory.
        record_new: Append hashes for files that are not yet recorded.

    Returns:
        A list of problems (empty if everything is consistent).
    """
    problems: list[str] = []
    recorded = read_hashes(prompts_dir)
    new_lines: list[str] = []
    for path in sorted(prompts_dir.glob("*/*.yaml")):
        key = f"{path.parent.name}/{path.name}"
        try:
            prompt = load_prompt(path)
        except PromptError as error:
            problems.append(str(error))
            continue
        if key not in recorded:
            if record_new:
                new_lines.append(f"{key}  {prompt.content_hash}")
            else:
                problems.append(f"{key}: not released (run prompts-check --record-new)")
        elif recorded[key] != prompt.content_hash:
            problems.append(f"{key}: changed after release; add a new version file instead")
    if new_lines:
        with (prompts_dir / HASHES_FILE).open("a", encoding="utf-8") as handle:
            handle.write("\n".join(new_lines) + "\n")
    return problems


class PromptRegistry:
    """Resolves prompt names to the active (or a requested) version."""

    def __init__(self, prompts_dir: Path | None = None, config_dir: Path | None = None) -> None:
        """Create the registry.

        Args:
            prompts_dir: Directory of prompt files; defaults to the configured one.
            config_dir: Directory containing ``prompts.yaml``; defaults to the configured one.
        """
        settings = get_settings()
        self.prompts_dir = prompts_dir or settings.prompts_dir
        with ((config_dir or settings.config_dir) / "prompts.yaml").open(encoding="utf-8") as fh:
            self.active: dict[str, str] = yaml.safe_load(fh)["active"]

    def get(self, name: str, version: str | None = None) -> Prompt:
        """Return a prompt.

        Args:
            name: Prompt name.
            version: Version label; defaults to the active version.

        Returns:
            The prompt.

        Raises:
            PromptError: If the prompt or version does not exist.
        """
        version = version or self.active.get(name)
        if version is None:
            raise PromptError(f"no active version configured for prompt {name!r}")
        path = self.prompts_dir / name / f"{version}.yaml"
        if not path.exists():
            raise PromptError(f"prompt {name}@{version} does not exist")
        return load_prompt(path)


@lru_cache
def get_registry() -> PromptRegistry:
    """Return the shared prompt registry.

    Returns:
        The cached :class:`PromptRegistry`.
    """
    return PromptRegistry()
