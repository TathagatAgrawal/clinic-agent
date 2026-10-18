"""Trained specialty router: a calibrated multinomial logistic regression on the query embedding.

The model is trained offline (see :mod:`clinic_agent.training.train`) and stored as plain numpy
arrays plus a JSON metadata file, so loading it cannot run code and the server needs no machine
learning library beyond numpy. At runtime it turns the query embedding and the patient's age band
into calibrated class probabilities; :func:`choose_specialties_classifier` then applies the same
safety posture as the similarity router: a specialist only when clearly the best choice, otherwise
General Medicine.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from clinic_agent.matching.specialty import SpecialtyDecision, SpecialtyScore

log = structlog.get_logger(__name__)
OUT_OF_SCOPE = "out_of_scope"
DEFAULT_CODE = "general_medicine"
# Age band edges in years: <2, 2-11, 12-17, 18-64, 65+.
AGE_EDGES = (2, 12, 18, 65)
AGE_FEATURES = len(AGE_EDGES) + 1


class RouterArtifactError(Exception):
    """The router artifact is missing, malformed or incompatible with the running configuration."""


def weights_path(base: Path) -> Path:
    """Path of the weights file of an artifact (``<base>.npz``; ``base`` may contain dots).

    Args:
        base: Artifact path without extension.

    Returns:
        The weights file path.
    """
    return base.parent / (base.name + ".npz")


def metadata_path(base: Path) -> Path:
    """Path of the metadata file of an artifact (``<base>.json``).

    Args:
        base: Artifact path without extension.

    Returns:
        The metadata file path.
    """
    return base.parent / (base.name + ".json")


def age_features(age_years: float, scale: float) -> np.ndarray:
    """One-hot age band, multiplied by ``scale``.

    Args:
        age_years: The patient's age in years.
        scale: Weight of the age features relative to the unit-length embedding.

    Returns:
        A vector of length :data:`AGE_FEATURES`.
    """
    band = int(np.searchsorted(AGE_EDGES, int(age_years), side="right"))
    features = np.zeros(AGE_FEATURES, dtype=np.float32)
    features[band] = scale
    return features


def build_features(query: np.ndarray, age_years: float, age_scale: float) -> np.ndarray:
    """Join the query embedding and the age-band features.

    Args:
        query: Unit-length query embedding.
        age_years: The patient's age in years.
        age_scale: Weight of the age features.

    Returns:
        The feature vector the classifier consumes.
    """
    return np.concatenate([query.astype(np.float32), age_features(age_years, age_scale)])


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax.

    Args:
        logits: ``(n, k)`` array of scores.

    Returns:
        ``(n, k)`` array of probabilities.
    """
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def apply_calibration(logits: np.ndarray, calibration: dict[str, Any]) -> np.ndarray:
    """Turn raw logits into calibrated probabilities.

    Args:
        logits: ``(n, k)`` array of classifier scores.
        calibration: ``{"kind": "none"}``, ``{"kind": "temperature", "temperature": t}`` or
            ``{"kind": "isotonic", "x": [...], "y": [...]}`` (one curve per class).

    Returns:
        ``(n, k)`` array of probabilities whose rows sum to one.

    Raises:
        RouterArtifactError: If the calibration kind is unknown.
    """
    kind = calibration["kind"]
    if kind == "none":
        return _softmax(logits)
    if kind == "temperature":
        return _softmax(logits / float(calibration["temperature"]))
    if kind == "isotonic":
        probs = _softmax(logits)
        curved = np.stack(
            [
                np.interp(
                    probs[:, i], np.asarray(calibration["x"][i]), np.asarray(calibration["y"][i])
                )
                for i in range(probs.shape[1])
            ],
            axis=1,
        )
        curved = np.clip(curved, 1e-6, None)
        return curved / curved.sum(axis=1, keepdims=True)
    raise RouterArtifactError(f"Unknown calibration kind {kind!r}")


@dataclass
class RouterModel:
    """A trained, calibrated router.

    Attributes:
        classes: Class names in the order of the weight rows.
        coef: ``(k, d)`` weight matrix.
        intercept: ``(k,)`` bias vector.
        age_scale: Weight of the age features the model was trained with.
        calibration: Calibration parameters, see :func:`apply_calibration`.
        metadata: Free-form training metadata (embedding model, data hashes, metrics, ...).
    """

    classes: list[str]
    coef: np.ndarray
    intercept: np.ndarray
    age_scale: float
    calibration: dict[str, Any]
    metadata: dict[str, Any]

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Calibrated class probabilities.

        Args:
            features: ``(n, d)`` feature matrix from :func:`build_features`.

        Returns:
            ``(n, k)`` probabilities in :attr:`classes` order.
        """
        return apply_calibration(features @ self.coef.T + self.intercept, self.calibration)

    def probabilities(self, query: np.ndarray, age_years: float) -> dict[str, float]:
        """Class probabilities for one query.

        Args:
            query: Unit-length query embedding.
            age_years: The patient's age in years.

        Returns:
            Probability of each class by name.
        """
        features = build_features(query, age_years, self.age_scale)[None, :]
        row = self.predict_proba(features)[0]
        return {name: float(p) for name, p in zip(self.classes, row, strict=True)}

    def save(self, base: Path) -> None:
        """Write ``<base>.npz`` (weights) and ``<base>.json`` (calibration and metadata).

        Args:
            base: Path without extension.
        """
        base.parent.mkdir(parents=True, exist_ok=True)
        np.savez(weights_path(base), coef=self.coef, intercept=self.intercept)
        document = {
            "classes": self.classes,
            "age_scale": self.age_scale,
            "calibration": self.calibration,
            "metadata": self.metadata,
        }
        metadata_path(base).write_text(json.dumps(document, indent=2) + "\n")

    @classmethod
    def load(cls, base: Path) -> RouterModel:
        """Load an artifact written by :meth:`save`.

        Args:
            base: Path without extension.

        Returns:
            The model.

        Raises:
            RouterArtifactError: If a file is missing or the contents are inconsistent.
        """
        npz, meta = weights_path(base), metadata_path(base)
        if not npz.exists() or not meta.exists():
            raise RouterArtifactError(f"Router artifact not found at {base}")
        try:
            document = json.loads(meta.read_text())
            with np.load(npz, allow_pickle=False) as weights:
                coef, intercept = weights["coef"], weights["intercept"]
            model = cls(
                classes=list(document["classes"]),
                coef=coef,
                intercept=intercept,
                age_scale=float(document["age_scale"]),
                calibration=dict(document["calibration"]),
                metadata=dict(document["metadata"]),
            )
        except (KeyError, ValueError, OSError) as exc:
            raise RouterArtifactError(f"Router artifact at {base} is malformed: {exc}") from exc
        if coef.shape[0] != len(model.classes) or intercept.shape != (len(model.classes),):
            raise RouterArtifactError("Router artifact weights do not match its class list")
        return model

    def check_compatible(self, embedding_model: str, specialty_codes: set[str]) -> None:
        """Verify the artifact matches the running configuration.

        Args:
            embedding_model: The configured embedding model name.
            specialty_codes: Codes of the clinic's specialties.

        Raises:
            RouterArtifactError: If the embedding model differs or a specialty has no class.
        """
        trained_with = self.metadata.get("embedding_model")
        if trained_with != embedding_model:
            raise RouterArtifactError(
                f"Router was trained with {trained_with!r}, configured model is {embedding_model!r}"
            )
        missing = specialty_codes - set(self.classes)
        if missing:
            raise RouterArtifactError(f"Router has no class for specialties {sorted(missing)}")


def score_specialties_classifier(
    probabilities: dict[str, float], specialties: list[Any], age_years: float
) -> list[SpecialtyScore]:
    """Wrap class probabilities as :class:`SpecialtyScore` objects (raw equals boosted).

    Args:
        probabilities: Probability of each class by name.
        specialties: ``SpecialtyEntry`` objects of the clinic.
        age_years: The patient's age in years.

    Returns:
        One score per specialty, in the input order. A specialty without a class gets 0.
    """
    age = int(age_years)
    return [
        SpecialtyScore(
            entry=entry,
            raw=probabilities.get(entry.code, 0.0),
            boosted=probabilities.get(entry.code, 0.0),
            eligible=entry.min_age <= age <= entry.max_age,
        )
        for entry in specialties
    ]


def choose_specialties_classifier(
    scores: list[SpecialtyScore],
    out_of_scope: float,
    *,
    p_min: float,
    delta_include: float,
) -> SpecialtyDecision:
    """Choose a specialist only when it is the most probable class and confident enough.

    Args:
        scores: Scores from :func:`score_specialties_classifier`.
        out_of_scope: Probability that the concern is outside the clinic's specialties.
        p_min: Minimum calibrated probability for choosing a specialist.
        delta_include: A second specialist is included when within this probability of the first.

    Returns:
        The decision with its reason codes. ``out_of_scope`` resolves to General Medicine.

    Raises:
        ValueError: If no eligible default specialty exists.
    """
    eligible = [score for score in scores if score.eligible]
    default = next((score for score in eligible if score.entry.is_default), None)
    if default is None:
        raise ValueError("No eligible default specialty is configured")
    specialists = sorted(
        (score for score in eligible if not score.entry.is_default),
        key=lambda score: score.boosted,
        reverse=True,
    )
    best = specialists[0] if specialists else None
    if (
        best is not None
        and best.boosted >= p_min
        and best.boosted >= default.boosted
        and best.boosted >= out_of_scope
    ):
        close = [s for s in specialists[1:] if best.boosted - s.boosted <= delta_include]
        return SpecialtyDecision([best, *close][:2], "matched", ["MATCHES_SPECIALTY"])
    best_p = best.boosted if best is not None else 0.0
    if out_of_scope >= max(default.boosted, best_p):
        code = "OUT_OF_SCOPE"
    elif default.boosted >= best_p:
        code = "GENERALIST_PREFERRED"
    else:
        code = "LOW_CONFIDENCE_DEFAULT"
    return SpecialtyDecision([default], "default_specialty", [code])


@lru_cache
def _load_checked(base: Path, embedding_model: str, codes: frozenset[str]) -> RouterModel | None:
    """Load and verify an artifact once per configuration; None (with a warning) if unusable.

    Args:
        base: Artifact path without extension.
        embedding_model: The configured embedding model name.
        codes: Codes of the clinic's specialties.

    Returns:
        The model, or None when it is missing, malformed or incompatible.
    """
    try:
        model = RouterModel.load(base)
        model.check_compatible(embedding_model, set(codes))
    except RouterArtifactError as exc:
        log.warning("matching.router_artifact_unusable", reason=str(exc))
        return None
    return model


def get_router_model(
    artifact: str, embedding_model: str, specialty_codes: set[str], root: Path
) -> RouterModel | None:
    """Return the verified router model, or None so the caller can use the similarity router.

    Args:
        artifact: Artifact path without extension, relative to ``root``.
        embedding_model: The configured embedding model name.
        specialty_codes: Codes of the clinic's specialties.
        root: Directory the artifact path is relative to.

    Returns:
        The model, or None when the artifact is unusable.
    """
    return _load_checked(root / artifact, embedding_model, frozenset(specialty_codes))
