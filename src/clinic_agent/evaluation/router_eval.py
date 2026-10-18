"""Side-by-side evaluation of the similarity router and the trained classifier router.

Both routers decide the same cases with the same ``acceptable`` labels, so the numbers are
directly comparable. The classifier artifact is trained on train+val, so val is never reported for
it here (its train-only val check is stored in the artifact metadata); the test split, which
training never sees, is the headline.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from clinic_agent.config import REPO_ROOT, RoutingPolicy, SpecialtyThresholds, get_settings
from clinic_agent.db.engine import get_session_factory
from clinic_agent.db.models import Specialty
from clinic_agent.evaluation.cases import RoutingCase, load_split, primary_label
from clinic_agent.evaluation.report import save_report
from clinic_agent.evaluation.routing import evaluate_routing
from clinic_agent.matching.classifier import RouterModel, build_features
from clinic_agent.matching.embeddings import Embedder, FastEmbedder, get_embedder
from clinic_agent.matching.index import SpecialtyEntry
from clinic_agent.matching.specialty import SpecialtyScore, choose_specialties, score_specialties
from clinic_agent.training.augment import perturb
from clinic_agent.training.dataset import CLASSES
from clinic_agent.training.metrics import (
    classifier_decisions,
    coverage_curve,
    entries_from_config,
    expected_calibration_error,
    reliability_table,
    slice_metrics,
    summarize_decisions,
)

HANDWRITTEN_IDS_PREFIXES = ("gm-", "pe-", "de-", "en-", "or-", "hd-")
P_MIN_GRID = tuple(round(float(x), 2) for x in np.arange(0.30, 0.96, 0.05))


def load_policy(name: str) -> RoutingPolicy:
    """Load a routing policy file by name.

    Args:
        name: File name inside the configuration directory.

    Returns:
        The validated policy.
    """
    with (get_settings().config_dir / name).open(encoding="utf-8") as handle:
        return RoutingPolicy.model_validate(yaml.safe_load(handle))


def classifier_probabilities(
    model: RouterModel, cases: list[RoutingCase], embedder: Embedder
) -> np.ndarray:
    """Calibrated class probabilities for each case.

    Args:
        model: The trained router.
        cases: The cases.
        embedder: The embedder used at runtime.

    Returns:
        An ``(n, k)`` array in the model's class order.
    """
    features = np.stack(
        [build_features(embedder.embed_query(c.concern), c.age, model.age_scale) for c in cases]
    )
    return model.predict_proba(features)


def similarity_entries(rows: list[dict[str, Any]], embedder: Embedder) -> list[SpecialtyEntry]:
    """Specialty entries with example-phrase vectors, built without a database.

    Args:
        rows: The ``specialties`` list of ``config/specialties.yaml``.
        embedder: The embedder (its ``embed_documents`` embeds the example phrases, as the index
            does).

    Returns:
        One entry per specialty with its example-phrase vectors.
    """
    entries = entries_from_config(rows)
    for entry, row in zip(entries, rows, strict=True):
        entry.exemplars = np.asarray(embedder.embed_documents(row["exemplars"]), dtype=np.float32)
    return entries


def similarity_scores(
    cases: list[RoutingCase],
    entries: list[SpecialtyEntry],
    embedder: Embedder,
    thresholds: SpecialtyThresholds,
) -> list[list[SpecialtyScore]]:
    """Score every case against the specialties' example phrases (no database).

    Args:
        cases: The cases.
        entries: Entries from :func:`similarity_entries`.
        embedder: The embedder used for the query vectors.
        thresholds: Scoring parameters (top-k and age boost).

    Returns:
        The specialty scores of each case.
    """
    return [
        score_specialties(embedder.embed_query(case.concern), entries, case.age, thresholds)
        for case in cases
    ]


def similarity_decisions_from_scores(
    scores: list[list[SpecialtyScore]], thresholds: SpecialtyThresholds
) -> list[tuple[str, str]]:
    """Apply the similarity decision rule to precomputed scores.

    Args:
        scores: Output of :func:`similarity_scores`.
        thresholds: The thresholds to apply.

    Returns:
        ``(chosen code, outcome)`` per case.
    """
    out = []
    for case_scores in scores:
        decision = choose_specialties(case_scores, thresholds)
        out.append((decision.selected[0].entry.code, decision.outcome))
    return out


def similarity_decisions(db: Session, cases: list[RoutingCase]) -> list[tuple[str, str]]:
    """Decisions of the similarity router with the active thresholds.

    Args:
        db: Database session with seeded specialties.
        cases: The cases.

    Returns:
        ``(chosen code, outcome)`` per case.
    """
    report = evaluate_routing(db, cases)
    return [(r.chosen, r.outcome) for r in report.results]


def _headline(metrics: dict[str, Any]) -> dict[str, Any]:
    """Keep the scalar headline metrics.

    Args:
        metrics: Output of ``summarize_decisions``.

    Returns:
        The metrics without per-class and confusion detail.
    """
    return {k: v for k, v in metrics.items() if k not in ("per_specialist", "confusion")}


def evaluate_both(
    db: Session | None,
    model: RouterModel | None,
    policy: RoutingPolicy,
    cases: list[RoutingCase],
    embedder: Embedder,
    entries: list,
    *,
    detail: bool = True,
) -> dict[str, Any]:
    """Evaluate the routers on one case list.

    Args:
        db: Database session for the similarity router; None skips it.
        model: The classifier; None skips it.
        policy: Policy supplying ``p_min`` and ``delta_include``.
        cases: The cases.
        embedder: The embedder.
        entries: Specialty entries (no vectors) for the classifier decision.
        detail: Whether to include slices, calibration and the coverage curve.

    Returns:
        Metrics per router.
    """
    result: dict[str, Any] = {}
    if db is not None:
        decisions = similarity_decisions(db, cases)
        summary = summarize_decisions(cases, decisions)
        result["similarity"] = {
            **summary,
            **({"slices": slice_metrics(cases, decisions)} if detail else {}),
        }
    if model is not None:
        probs = classifier_probabilities(model, cases, embedder)
        decisions = classifier_decisions(
            cases,
            probs,
            model.classes,
            entries,
            p_min=policy.router.p_min,
            delta_include=policy.router.delta_include,
        )
        summary = summarize_decisions(cases, decisions)
        result["classifier"] = summary
        if detail:
            y = np.array([CLASSES.index(primary_label(c)) for c in cases])
            result["classifier"]["slices"] = slice_metrics(cases, decisions)
            result["classifier"]["ece"] = expected_calibration_error(probs, y)
            result["classifier"]["reliability"] = reliability_table(probs, y)
            result["classifier"]["class_accuracy"] = float((probs.argmax(axis=1) == y).mean())
            result["classifier"]["coverage_curve"] = coverage_curve(
                cases,
                probs,
                model.classes,
                entries,
                delta_include=policy.router.delta_include,
                grid=P_MIN_GRID,
            )
    return result


def _print_table(title: str, block: dict[str, Any]) -> None:
    """Print the headline metrics of each router in a block.

    Args:
        title: Heading.
        block: Output of :func:`evaluate_both`.
    """
    print(f"\n{title}")
    print(
        f"  {'router':12} {'cases':>5} {'top1':>7} {'fallback':>9} {'wrong':>7} {'oos->spec':>10}"
    )
    for name, metrics in block.items():
        print(
            f"  {name:12} {metrics['cases']:5d} {metrics['top1_accuracy'] * 100:6.1f}% "
            f"{metrics['fallback_rate'] * 100:8.1f}% "
            f"{metrics['wrong_specialist_rate'] * 100:6.1f}% "
            f"{metrics['out_of_scope_to_specialist_rate'] * 100:9.1f}%"
        )


def run_router_comparison(args: argparse.Namespace) -> int:
    """Compare the routers on the test or held-out split and write a report.

    Args:
        args: Parsed arguments (``router``, ``classifier_policy``, ``split``, ``artifact``,
            ``p_min``).

    Returns:
        ``0`` on success, ``1`` if the database or the classifier artifact is unavailable.
    """
    policy = load_policy(args.classifier_policy)
    if args.p_min is not None:
        policy.router.p_min = args.p_min
    artifact = args.artifact or policy.router.artifact
    app_embedder = get_embedder()
    with (get_settings().config_dir / "specialties.yaml").open(encoding="utf-8") as handle:
        entries = entries_from_config(yaml.safe_load(handle)["specialties"])
    model = None
    clf_embedder: Embedder = app_embedder
    if args.router in ("classifier", "both"):
        model = RouterModel.load(REPO_ROOT / artifact)
        trained_with = model.metadata.get("embedding_model")
        if trained_with != app_embedder.model_name:
            clf_embedder = FastEmbedder(trained_with)
        model.check_compatible(clf_embedder.model_name, {e.code for e in entries})
    with get_session_factory()() as db:
        use_db = args.router in ("similarity", "both")
        if use_db and not db.scalar(select(func.count()).select_from(Specialty)):
            print("No specialties found. Run `clinic-agent seed` first.")
            return 1
        session = db if use_db else None
        cases = load_split(args.split)
        payload: dict[str, Any] = {
            "classifier_policy": policy.version,
            "artifact": artifact,
            "p_min": policy.router.p_min,
            "split": args.split,
            "labels_clinician_reviewed": False,
        }
        blocks = {args.split: cases}
        if args.split == "test":
            handwritten = [c for c in cases if c.id.startswith(HANDWRITTEN_IDS_PREFIXES)]
            blocks["test_handwritten"] = handwritten
            blocks["test_generated"] = [c for c in cases if c not in handwritten]
        for name, subset in blocks.items():
            block = evaluate_both(
                session, model, policy, subset, clf_embedder, entries, detail=name == args.split
            )
            payload[name] = block
            _print_table(
                f"{name} ({len(subset)} cases)", {k: _headline(v) for k, v in block.items()}
            )
        for kind in ("typos", "filler"):
            block = evaluate_both(
                session, model, policy, perturb(cases, kind), clf_embedder, entries, detail=False
            )
            payload[f"{args.split}_{kind}"] = block
            _print_table(
                f"{args.split} with {kind} ({len(cases)} cases)",
                {k: _headline(v) for k, v in block.items()},
            )
        if model is not None:
            payload["training_metadata"] = {
                k: model.metadata[k]
                for k in (
                    "version",
                    "embedding_model",
                    "trained_at",
                    "git_commit",
                    "hyperparameters",
                    "cv_decision_metrics",
                    "val_holdout_train_only_model",
                    "calibration_cv",
                )
                if k in model.metadata
            }
    label = Path(artifact).name
    name = f"routing-compare-{args.split}-{args.router}-{label}"
    print(f"\nReport saved to {save_report(name, payload)}")
    return 0
