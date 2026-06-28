"""Local sentence-transformer embeddings (all-MiniLM-L6-v2, 384-dim)."""
from __future__ import annotations

import hashlib
import threading
from typing import Protocol

EMBEDDING_DIM = 384
MODEL_NAME = "all-MiniLM-L6-v2"


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...

    def warmup(self) -> None: ...


class SentenceTransformerEmbedder:
    """Lazy-loaded MiniLM embedder — no external API.

    ``embed`` and ``warmup`` are blocking/CPU-bound and may be called from
    worker threads (via ``asyncio.to_thread``), so a lock guards the one-time
    load to avoid two threads constructing the model concurrently.
    """

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self._model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        # HF offline flags are set in app.config at import time so this loads
        # from the local cache without a network probe.
        if self._model is None:
            with self._lock:
                if self._model is None:  # re-check after acquiring the lock
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self._model_name)
        return self._model

    def warmup(self) -> None:
        """Eagerly load the weights (call off the event loop, e.g. at startup)."""
        self._load()

    def embed(self, text: str) -> list[float]:
        model = self._load()
        vector = model.encode(text, normalize_embeddings=True)
        return vector.tolist()


class DeterministicEmbedder:
    """Fast deterministic vectors for unit tests (no model download)."""

    def warmup(self) -> None:  # nothing to load
        return None

    def embed(self, text: str) -> list[float]:
        seed = hashlib.sha256(text.encode()).digest()
        floats: list[float] = []
        for i in range(EMBEDDING_DIM):
            chunk = hashlib.sha256(seed + i.to_bytes(4, "big")).digest()
            val = int.from_bytes(chunk[:4], "big") / (2**32) * 2.0 - 1.0
            floats.append(val)
        norm = sum(x * x for x in floats) ** 0.5 or 1.0
        return [x / norm for x in floats]
