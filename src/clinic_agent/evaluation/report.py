"""Printing and saving evaluation reports."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from clinic_agent.evaluation.cases import EVAL_DIR

REPORTS_DIR = EVAL_DIR / "reports"


def save_report(name: str, payload: dict[str, Any], reports_dir: Path | None = None) -> Path:
    """Write a report as JSON, named with today's date.

    Args:
        name: Report name, for example ``routing-embedding-only``.
        payload: JSON-serializable report content.
        reports_dir: Output directory; defaults to ``eval/reports``.

    Returns:
        The written path.
    """
    directory = reports_dir or REPORTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}-{date.today().isoformat()}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    return path


def format_metrics(title: str, metrics: dict[str, Any]) -> str:
    """Format metrics as aligned text lines.

    Args:
        title: Heading.
        metrics: Name to value; floats in [0, 1] are shown as percentages.

    Returns:
        The formatted block.
    """
    lines = [title]
    for key, value in metrics.items():
        if isinstance(value, float) and 0 <= value <= 1:
            shown = f"{value * 100:5.1f}%"
        else:
            shown = str(value)
        lines.append(f"  {key:34} {shown}")
    return "\n".join(lines)
