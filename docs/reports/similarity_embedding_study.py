"""Similarity router with bge-small and bge-base embeddings, with and without re-tuned thresholds.

Run from the repository root:
``uv run python docs/reports/similarity_embedding_study.py``.
Thresholds are re-tuned on the training+validation cases only (smallest fallback rate with at
most 1% wrong specialists, the same criterion that set the classifier's ``p_min``); the
development test and held-out splits are only used to evaluate (and, for the frontier curves, to
draw what the best possible thresholds could do).
Output: ``docs/reports/router_similarity_study.json``.
"""

from __future__ import annotations

import json

import numpy as np
import yaml

from clinic_agent.config import REPO_ROOT, SpecialtyThresholds, get_settings
from clinic_agent.evaluation.cases import load_split
from clinic_agent.evaluation.router_eval import (
    HANDWRITTEN_IDS_PREFIXES,
    similarity_decisions_from_scores,
    similarity_entries,
    similarity_scores,
)
from clinic_agent.matching.embeddings import FastEmbedder
from clinic_agent.training.augment import perturb
from clinic_agent.training.metrics import summarize_decisions

OUT = REPO_ROOT / "docs" / "reports" / "router_similarity_study.json"
MODELS = {"bge-small": "BAAI/bge-small-en-v1.5", "bge-base": "BAAI/bge-base-en-v1.5"}
V2 = SpecialtyThresholds(
    tau_high=0.66, tau_low=0.45, margin_over_default=0.06, delta_include=0.02,
    age_boost=0.05, exemplar_top_k=2,
)  # fmt: skip
MAX_WRONG = 0.01


def thresholds(tau_high: float, margin: float) -> SpecialtyThresholds:
    """Build thresholds that differ from v2 only in the two tuned values.

    Args:
        tau_high: Minimum boosted similarity of a specialist.
        margin: Minimum lead over General Medicine.

    Returns:
        The thresholds.
    """
    return V2.model_copy(update={"tau_high": tau_high, "margin_over_default": margin})


def headline(cases, decisions) -> dict:
    """Scalar metrics of a set of decisions.

    Args:
        cases: The cases.
        decisions: ``(chosen, outcome)`` per case.

    Returns:
        Top-1, fallback, wrong-specialist and out-of-scope leakage rates plus counts.
    """
    m = summarize_decisions(cases, decisions)
    return {
        "cases": m["cases"],
        "top1_accuracy": round(m["top1_accuracy"], 4),
        "fallback_rate": round(m["fallback_rate"], 4),
        "wrong_specialist_rate": round(m["wrong_specialist_rate"], 4),
        "wrong_specialist_count": round(m["wrong_specialist_rate"] * m["cases"]),
        "out_of_scope_to_specialist_rate": round(m["out_of_scope_to_specialist_rate"], 4),
        "specialist_cases_sent_to_default_rate": round(
            m["specialist_cases_sent_to_default_rate"], 4
        ),
    }


def main() -> None:
    """Run the study and write the JSON."""
    rows = yaml.safe_load((get_settings().config_dir / "specialties.yaml").read_text())[
        "specialties"
    ]
    tune = load_split("train") + load_split("val")
    dev = load_split("test")
    held = load_split("heldout")
    sets = {
        "dev_test": dev,
        "dev_test_handwritten": [c for c in dev if c.id.startswith(HANDWRITTEN_IDS_PREFIXES)],
        "heldout": held,
        "heldout_typos": perturb(held, "typos"),
        "heldout_filler": perturb(held, "filler"),
    }
    result: dict = {"tuning_cases": len(tune), "max_wrong_rate": MAX_WRONG}
    for name, model in MODELS.items():
        embedder = FastEmbedder(model)
        entries = similarity_entries(rows, embedder)
        tune_scores = similarity_scores(tune, entries, embedder, V2)
        grid = []
        for tau in np.arange(0.40, 0.96, 0.01):
            for margin in np.arange(0.0, 0.21, 0.01):
                th = thresholds(round(float(tau), 2), round(float(margin), 2))
                m = summarize_decisions(tune, similarity_decisions_from_scores(tune_scores, th))
                grid.append((round(float(tau), 2), round(float(margin), 2), m))
        feasible = [g for g in grid if g[2]["wrong_specialist_rate"] <= MAX_WRONG]
        best = min(feasible, key=lambda g: (g[2]["fallback_rate"], -g[2]["top1_accuracy"]))
        tuned = thresholds(best[0], best[1])
        block: dict = {
            "tuned_thresholds": {"tau_high": best[0], "margin_over_default": best[1]},
            "tuning_set_metrics": {
                "fallback_rate": round(best[2]["fallback_rate"], 4),
                "wrong_specialist_rate": round(best[2]["wrong_specialist_rate"], 4),
                "top1_accuracy": round(best[2]["top1_accuracy"], 4),
            },
            "v2_on_tuning_set": headline(tune, similarity_decisions_from_scores(tune_scores, V2)),
        }
        for label, th in (("v2_thresholds", V2), ("retuned_thresholds", tuned)):
            block[label] = {}
            for split_name, cases in sets.items():
                scores = similarity_scores(cases, entries, embedder, th)
                block[label][split_name] = headline(
                    cases, similarity_decisions_from_scores(scores, th)
                )
        # Frontier: best achievable (coverage, wrong rate) over the whole threshold grid, scored
        # on each evaluation split. This is generous to the similarity router (an oracle choice).
        block["frontier"] = {}
        for split_name in ("dev_test", "heldout"):
            cases = sets[split_name]
            scores = similarity_scores(cases, entries, embedder, V2)
            points = {}
            for tau in np.arange(0.40, 0.96, 0.01):
                for margin in np.arange(0.0, 0.21, 0.02):
                    th = thresholds(round(float(tau), 2), round(float(margin), 2))
                    m = summarize_decisions(cases, similarity_decisions_from_scores(scores, th))
                    points[
                        (round(1 - m["fallback_rate"], 4), round(m["wrong_specialist_rate"], 4))
                    ] = 1
            block["frontier"][split_name] = sorted(points)
        # Score distribution: the best specialist's boosted similarity on the tuning set.
        top = [
            max(
                (s.boosted for s in case_scores if not s.entry.is_default and s.eligible), default=0
            )
            for case_scores in tune_scores
        ]
        block["specialist_similarity_percentiles"] = {
            str(p): round(float(np.percentile(top, p)), 3) for p in (10, 50, 90)
        }
        result[name] = block
        print(name, json.dumps(block["tuned_thresholds"]), flush=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
