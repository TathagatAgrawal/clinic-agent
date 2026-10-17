"""In-memory embedding index of specialty example phrases and doctor focus profiles.

Vectors are stored in Postgres (``real[]``) and loaded into NumPy arrays. Rows whose text changed or
whose model differs are re-embedded automatically. With tens of doctors and a few hundred phrases
a vector database is unnecessary.
"""

from __future__ import annotations

import hashlib
import threading
import uuid
from dataclasses import dataclass

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinic_agent.db.models import Doctor, Specialty, SpecialtyExemplar
from clinic_agent.matching.embeddings import Embedder, get_embedder


@dataclass
class SpecialtyEntry:
    """A specialty with its example-phrase vectors.

    Attributes:
        id: Specialty id.
        code: Stable code, for example ``general_medicine``.
        name: Display name.
        description: One-sentence description.
        min_age: Lowest eligible age in years.
        max_age: Highest eligible age in years.
        preferred_min_age: Lower bound of the ranking-boost age range, if any.
        preferred_max_age: Upper bound of the ranking-boost age range, if any.
        is_default: Whether this is the clinic's default entry specialty.
        exemplars: ``(n, dim)`` array of example-phrase vectors.
    """

    id: uuid.UUID
    code: str
    name: str
    description: str
    min_age: int
    max_age: int
    preferred_min_age: int | None
    preferred_max_age: int | None
    is_default: bool
    exemplars: np.ndarray


@dataclass
class EmbeddingIndex:
    """Loaded vectors for specialties and doctors.

    Attributes:
        model_name: The embedding model the vectors came from.
        specialties: Specialty entries.
        doctor_focus: Doctor id to focus-profile vector.
    """

    model_name: str
    specialties: list[SpecialtyEntry]
    doctor_focus: dict[uuid.UUID, np.ndarray]


def _sha(text: str) -> str:
    """Hash text for change detection.

    Args:
        text: The text.

    Returns:
        The SHA-256 hex digest.
    """
    return hashlib.sha256(text.encode()).hexdigest()


def ensure_embeddings(db: Session, embedder: Embedder) -> int:
    """Compute and store any missing or outdated embeddings.

    Args:
        db: Database session (the caller commits).
        embedder: The embedder to use.

    Returns:
        The number of vectors computed.
    """
    computed = 0
    exemplars = [
        ex
        for ex in db.scalars(select(SpecialtyExemplar))
        if ex.embedding is None or ex.embedding_model != embedder.model_name
    ]
    if exemplars:
        vectors = embedder.embed_documents([ex.text for ex in exemplars])
        for exemplar, vector in zip(exemplars, vectors, strict=True):
            exemplar.embedding = vector.tolist()
            exemplar.embedding_model = embedder.model_name
        computed += len(exemplars)
    doctors = [
        doctor
        for doctor in db.scalars(select(Doctor))
        if doctor.focus_embedding is None
        or doctor.embedding_model != embedder.model_name
        or doctor.focus_hash != _sha(doctor.focus_text)
    ]
    if doctors:
        vectors = embedder.embed_documents([doctor.focus_text for doctor in doctors])
        for doctor, vector in zip(doctors, vectors, strict=True):
            doctor.focus_embedding = vector.tolist()
            doctor.embedding_model = embedder.model_name
            doctor.focus_hash = _sha(doctor.focus_text)
        computed += len(doctors)
    db.flush()
    return computed


def build_index(db: Session, embedder: Embedder) -> EmbeddingIndex:
    """Ensure embeddings exist, then load them into memory.

    Args:
        db: Database session.
        embedder: The embedder to use.

    Returns:
        A fresh index.
    """
    ensure_embeddings(db, embedder)
    entries = []
    for specialty in db.scalars(select(Specialty).order_by(Specialty.code)):
        vectors = [
            ex.embedding
            for ex in db.scalars(
                select(SpecialtyExemplar).where(SpecialtyExemplar.specialty_id == specialty.id)
            )
            if ex.embedding is not None
        ]
        entries.append(
            SpecialtyEntry(
                id=specialty.id,
                code=specialty.code,
                name=specialty.name,
                description=specialty.description,
                min_age=specialty.min_age,
                max_age=specialty.max_age,
                preferred_min_age=specialty.preferred_min_age,
                preferred_max_age=specialty.preferred_max_age,
                is_default=specialty.is_default,
                exemplars=np.array(vectors, dtype=np.float32).reshape(len(vectors), -1),
            )
        )
    focus = {
        doctor.id: np.array(doctor.focus_embedding, dtype=np.float32)
        for doctor in db.scalars(select(Doctor))
        if doctor.focus_embedding is not None
    }
    return EmbeddingIndex(embedder.model_name, entries, focus)


_index: EmbeddingIndex | None = None
_lock = threading.Lock()


def get_index(db: Session, embedder: Embedder | None = None) -> EmbeddingIndex:
    """Return the shared index, building it on first use.

    Args:
        db: Database session used if the index must be built.
        embedder: Embedder override; defaults to the shared one.

    Returns:
        The cached index.
    """
    global _index
    embedder = embedder or get_embedder()
    with _lock:
        if _index is None or _index.model_name != embedder.model_name:
            _index = build_index(db, embedder)
        return _index


def invalidate_index() -> None:
    """Drop the cached index so the next use rebuilds it (after seeding or profile changes)."""
    global _index
    with _lock:
        _index = None
