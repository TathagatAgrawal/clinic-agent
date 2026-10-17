"""Local text embeddings (fastembed, ONNX). Patient text never leaves this process."""

from __future__ import annotations

import threading
from typing import Protocol

import numpy as np

from clinic_agent.config import get_settings

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    """Anything that can embed documents and queries into unit-length vectors."""

    model_name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed passages such as specialty example phrases or doctor profiles.

        Args:
            texts: The texts to embed.

        Returns:
            An ``(n, dim)`` array of L2-normalized vectors.
        """
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a patient's concern as a retrieval query.

        Args:
            text: The query text.

        Returns:
            A unit-length vector.
        """
        ...


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize each row.

    Args:
        vectors: An ``(n, dim)`` array.

    Returns:
        The array with unit-length rows (zero rows are left as zeros).
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class FastEmbedder:
    """fastembed-backed embedder that loads its model lazily and thread-safely."""

    def __init__(self, model_name: str | None = None) -> None:
        """Create the embedder without loading the model.

        Args:
            model_name: fastembed model id; defaults to the configured one.
        """
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self._cache_dir = str(settings.embedding_cache_dir)
        self._model = None
        self._lock = threading.Lock()

    def _load(self):  # noqa: ANN202
        """Load the model on first use.

        Returns:
            The fastembed ``TextEmbedding`` instance.
        """
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(self.model_name, cache_dir=self._cache_dir)
            return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed passages.

        Args:
            texts: The texts to embed.

        Returns:
            An ``(n, dim)`` array of unit-length vectors.
        """
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return _normalize(np.array(list(self._load().embed(texts)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a query using the retrieval instruction prefix.

        Args:
            text: The query text.

        Returns:
            A unit-length vector.
        """
        vectors = list(self._load().embed([QUERY_PREFIX + text]))
        return _normalize(np.array(vectors, dtype=np.float32))[0]


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    """Return the process-wide embedder.

    Returns:
        The shared embedder (a :class:`FastEmbedder` unless replaced for tests).
    """
    global _embedder
    if _embedder is None:
        _embedder = FastEmbedder()
    return _embedder


def set_embedder(embedder: Embedder | None) -> None:
    """Replace the shared embedder (used by tests); None restores the default.

    Args:
        embedder: The embedder to use, or None.
    """
    global _embedder
    _embedder = embedder
