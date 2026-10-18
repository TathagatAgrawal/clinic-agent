"""Train, calibrate and package the specialty router (``clinic-agent train-router``).

Selection of hyperparameters, the calibration method and ``p_min`` uses family-grouped,
stratified cross-validation over train+val, so related phrasings never sit on both sides of a
split. The train-only model is also scored on val as a sanity check. The test split is never
touched here; it is evaluated by ``eval-routing``.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from clinic_agent.config import REPO_ROOT, get_settings
from clinic_agent.evaluation.cases import EVAL_DIR, RoutingCase, load_split, primary_label
from clinic_agent.matching.classifier import (
    AGE_FEATURES,
    RouterModel,
    age_features,
    apply_calibration,
    metadata_path,
    weights_path,
)
from clinic_agent.matching.embeddings import Embedder, FastEmbedder
from clinic_agent.training.augment import KINDS, perturb
from clinic_agent.training.dataset import CLASSES, validate
from clinic_agent.training.metrics import (
    coverage_curve,
    decision_metrics,
    entries_from_config,
    expected_calibration_error,
    reliability_table,
)

MODELS_DIR = REPO_ROOT / "models"
DEFAULT_ARTIFACT = MODELS_DIR / "routing_classifier.v1"
C_GRID = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
AGE_SCALE_GRID = (0.0, 0.2, 0.4, 0.8, 1.5, 3.0)
P_MIN_GRID = tuple(round(x, 2) for x in np.arange(0.30, 0.96, 0.01))
DELTA_INCLUDE = 0.05
MAX_WRONG_RATE = 0.01
FOLDS = 5


def embed_cases(cases: list[RoutingCase], embedder: Embedder) -> np.ndarray:
    """Embed case texts exactly as the runtime embeds a query.

    Args:
        cases: The cases.
        embedder: The embedder.

    Returns:
        An ``(n, dim)`` array of unit-length query vectors.
    """
    return np.stack([embedder.embed_query(case.concern) for case in cases])


def _label_indices(cases: list[RoutingCase]) -> np.ndarray:
    """Class index of each case.

    Args:
        cases: The cases.

    Returns:
        An ``(n,)`` integer array following :data:`CLASSES`.
    """
    return np.array([CLASSES.index(primary_label(case)) for case in cases])


def _features(embeddings: np.ndarray, cases: list[RoutingCase], age_scale: float) -> np.ndarray:
    """Join embeddings and age-band features.

    Args:
        embeddings: ``(n, dim)`` query vectors.
        cases: The cases (for their ages).
        age_scale: Weight of the age features.

    Returns:
        An ``(n, dim + AGE_FEATURES)`` matrix.
    """
    ages = np.stack([age_features(case.age, age_scale) for case in cases])
    return np.concatenate([embeddings, ages], axis=1)


def _fit(x: np.ndarray, y: np.ndarray, c: float) -> LogisticRegression:
    """Fit a multinomial logistic regression.

    Args:
        x: Feature matrix.
        y: Class indices.
        c: Inverse L2 regularization strength.

    Returns:
        The fitted model.
    """
    return LogisticRegression(C=c, max_iter=3000).fit(x, y)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax.

    Args:
        logits: ``(n, k)`` scores.

    Returns:
        ``(n, k)`` probabilities.
    """
    return apply_calibration(logits, {"kind": "none"})


def _nll(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log-likelihood of the true class.

    Args:
        probs: ``(n, k)`` probabilities.
        y: Class indices.

    Returns:
        The mean log loss.
    """
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-9, None)).mean())


def _folds(y: np.ndarray, groups: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Family-grouped, class-stratified folds.

    Args:
        y: Class indices.
        groups: Group id (scenario family) of each case.
        seed: Shuffle seed.

    Returns:
        ``(train indices, held-out indices)`` pairs.
    """
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y, groups))


def _with_augmented(
    x: np.ndarray, y: np.ndarray, x_aug: list[np.ndarray], rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Training rows plus their perturbed copies.

    Args:
        x: Feature matrix of the original cases.
        y: Class indices.
        x_aug: One feature matrix per perturbation, aligned with ``x``.
        rows: Indices of the cases to train on.

    Returns:
        The stacked features and labels.
    """
    stacked = np.concatenate([x[rows], *(a[rows] for a in x_aug)])
    return stacked, np.tile(y[rows], 1 + len(x_aug))


def out_of_fold_logits(
    x: np.ndarray,
    y: np.ndarray,
    c: float,
    folds: list[tuple[np.ndarray, np.ndarray]],
    x_aug: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Logits for every case from a model that never saw its family.

    Args:
        x: Feature matrix.
        y: Class indices.
        c: Regularization parameter.
        folds: Cross-validation folds.
        x_aug: Optional perturbed copies of ``x`` (same cases, same labels) added to the training
            side of every fold; held-out cases are always the originals.

    Returns:
        An ``(n, k)`` array of logits.
    """
    logits = np.zeros((len(y), len(CLASSES)))
    for train, held in folds:
        x_train, y_train = _with_augmented(x, y, x_aug or [], train)
        logits[held] = _fit(x_train, y_train, c).decision_function(x[held])
    return logits


def fit_calibration(kind: str, logits: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Fit a calibration of the given kind on out-of-fold logits.

    Args:
        kind: ``none``, ``temperature`` or ``isotonic``.
        logits: ``(n, k)`` out-of-fold logits.
        y: Class indices.

    Returns:
        Calibration parameters understood by :func:`apply_calibration`.

    Raises:
        ValueError: If the kind is unknown.
    """
    if kind == "none":
        return {"kind": "none"}
    if kind == "temperature":
        result = minimize_scalar(
            lambda t: _nll(_softmax(logits / t), y), bounds=(0.05, 20.0), method="bounded"
        )
        return {"kind": "temperature", "temperature": float(result.x)}
    if kind == "isotonic":
        probs = _softmax(logits)
        xs, ys = [], []
        for i in range(probs.shape[1]):
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(probs[:, i], (y == i).astype(float))
            xs.append([float(v) for v in iso.X_thresholds_])
            ys.append([float(v) for v in iso.y_thresholds_])
        return {"kind": "isotonic", "x": xs, "y": ys}
    raise ValueError(f"Unknown calibration kind {kind!r}")


def cross_fitted_probs(
    kind: str, logits: np.ndarray, y: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    """Calibrated probabilities for every case from calibrators that never saw its fold.

    Args:
        kind: Calibration kind.
        logits: Out-of-fold logits.
        y: Class indices.
        folds: Cross-validation folds.

    Returns:
        An ``(n, k)`` array of calibrated probabilities.
    """
    probs = np.zeros_like(logits)
    for train, held in folds:
        calibration = fit_calibration(kind, logits[train], y[train])
        probs[held] = apply_calibration(logits[held], calibration)
    return probs


def _sha(path: Path) -> str:
    """SHA-256 of a file.

    Args:
        path: The file.

    Returns:
        The hex digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str | None:
    """Current git commit, if available.

    Returns:
        The commit hash or None.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def train_router(
    out: Path = DEFAULT_ARTIFACT,
    *,
    embedder: Embedder | None = None,
    seed: int = 0,
    log=print,  # noqa: ANN001
) -> RouterModel:
    """Run the full training procedure and write the artifact.

    Args:
        out: Artifact path without extension.
        embedder: Embedder; defaults to the configured fastembed model.
        seed: Random seed for the cross-validation folds.
        log: Function receiving progress lines.

    Returns:
        The trained model (also saved to ``out``).

    Raises:
        ValueError: If the dataset has problems.
    """
    embedder = embedder or FastEmbedder()
    settings = get_settings()
    train, val = load_split("train"), load_split("val")
    report = validate({"train": train, "val": val})
    if report.problems:
        raise ValueError("Dataset problems: " + "; ".join(report.problems[:5]))
    with (settings.config_dir / "specialties.yaml").open(encoding="utf-8") as handle:
        entries = entries_from_config(yaml.safe_load(handle)["specialties"])

    log(f"Embedding {len(train) + len(val)} cases with {embedder.model_name} ...")
    cases = train + val
    embeddings = embed_cases(cases, embedder)
    augmented = [
        (perturbed, embed_cases(perturbed, embedder))
        for perturbed in (perturb(cases, kind, seed=seed + 1) for kind in KINDS)
    ]
    y = _label_indices(cases)
    groups = np.array([case.family or case.id for case in cases])
    folds = _folds(y, groups, seed)

    log("Selecting C and age scale by grouped cross-validated log loss ...")
    grid_results = []
    for age_scale in AGE_SCALE_GRID:
        x = _features(embeddings, cases, age_scale)
        x_aug = [_features(emb, pert, age_scale) for pert, emb in augmented]
        for c in C_GRID:
            probs = _softmax(out_of_fold_logits(x, y, c, folds, x_aug))
            grid_results.append(
                {
                    "C": c,
                    "age_scale": age_scale,
                    "log_loss": _nll(probs, y),
                    "accuracy": float((probs.argmax(axis=1) == y).mean()),
                }
            )
    best = min(grid_results, key=lambda row: row["log_loss"])
    c, age_scale = best["C"], best["age_scale"]
    log(f"  chosen C={c}, age_scale={age_scale}: {best}")

    x = _features(embeddings, cases, age_scale)
    x_aug = [_features(emb, pert, age_scale) for pert, emb in augmented]
    logits = out_of_fold_logits(x, y, c, folds, x_aug)
    calibration_results = {}
    for kind in ("none", "temperature", "isotonic"):
        probs = cross_fitted_probs(kind, logits, y, folds)
        calibration_results[kind] = {
            "ece": expected_calibration_error(probs, y),
            "log_loss": _nll(probs, y),
        }
        log(f"  calibration {kind}: {calibration_results[kind]}")
    # Prefer the simpler calibrator unless a more flexible one is clearly better calibrated.
    calibration_kind = "none"
    for kind in ("temperature", "isotonic"):
        if calibration_results[kind]["ece"] <= calibration_results[calibration_kind]["ece"] - 0.005:
            calibration_kind = kind
    log(f"  chosen calibration: {calibration_kind}")
    calibrated = cross_fitted_probs(calibration_kind, logits, y, folds)

    curve = coverage_curve(
        cases, calibrated, list(CLASSES), entries, delta_include=DELTA_INCLUDE, grid=P_MIN_GRID
    )
    feasible = [row for row in curve if row["wrong_specialist_rate"] <= MAX_WRONG_RATE]
    p_min = min(row["p_min"] for row in feasible) if feasible else max(P_MIN_GRID)
    log(f"  chosen p_min={p_min} (wrong-specialist rate <= {MAX_WRONG_RATE} in cross-validation)")
    cv_metrics = decision_metrics(
        cases, calibrated, list(CLASSES), entries, p_min=p_min, delta_include=DELTA_INCLUDE
    )

    # Sanity check: train-only model, calibrated on train out-of-fold logits, scored on val.
    n_train = len(train)
    train_folds = _folds(y[:n_train], groups[:n_train], seed)
    train_aug = [a[:n_train] for a in x_aug]
    train_logits = out_of_fold_logits(x[:n_train], y[:n_train], c, train_folds, train_aug)
    train_cal = fit_calibration(calibration_kind, train_logits, y[:n_train])
    x_fit, y_fit = _with_augmented(x[:n_train], y[:n_train], train_aug, np.arange(n_train))
    train_model = _fit(x_fit, y_fit, c)
    val_probs = apply_calibration(train_model.decision_function(x[n_train:]), train_cal)
    val_metrics = decision_metrics(
        val, val_probs, list(CLASSES), entries, p_min=p_min, delta_include=DELTA_INCLUDE
    )
    val_metrics["ece"] = expected_calibration_error(val_probs, y[n_train:])
    log(
        f"  train-only model on val: { {k: v for k, v in val_metrics.items() if k != 'confusion'} }"
    )

    x_all, y_all = _with_augmented(x, y, x_aug, np.arange(len(y)))
    final = _fit(x_all, y_all, c)
    calibration = fit_calibration(calibration_kind, logits, y)
    metadata = {
        "version": out.name.rsplit(".", 1)[-1],
        "embedding_model": embedder.model_name,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "seed": seed,
        "training_data": {
            "routing_train.yaml": _sha(EVAL_DIR / "routing_train.yaml"),
            "routing_val.yaml": _sha(EVAL_DIR / "routing_val.yaml"),
            "cases": len(cases),
        },
        "hyperparameters": {"C": c, "age_scale": age_scale, "age_features": AGE_FEATURES},
        "augmentation": list(KINDS),
        "recommended_policy": {"p_min": p_min, "delta_include": DELTA_INCLUDE},
        "grid": grid_results,
        "calibration_cv": calibration_results,
        "cv_decision_metrics": {k: v for k, v in cv_metrics.items() if k != "confusion"},
        "cv_reliability": reliability_table(calibrated, y),
        "cv_coverage_curve": curve,
        "val_holdout_train_only_model": {k: v for k, v in val_metrics.items() if k != "confusion"},
    }
    model = RouterModel(
        classes=list(CLASSES),
        coef=np.asarray(final.coef_, dtype=np.float32),
        intercept=np.asarray(final.intercept_, dtype=np.float32),
        age_scale=float(age_scale),
        calibration=calibration,
        metadata=metadata,
    )
    model.save(out)
    log(f"Saved {weights_path(out)} and {metadata_path(out)}")
    return model


def run_train_router(args: argparse.Namespace) -> int:
    """CLI handler of ``train-router``.

    Args:
        args: Parsed arguments (``out``, ``seed``).

    Returns:
        ``0`` on success.
    """
    embedder = FastEmbedder(args.embedding_model) if args.embedding_model else None
    train_router(
        Path(args.out) if args.out else DEFAULT_ARTIFACT, embedder=embedder, seed=args.seed
    )
    return 0
