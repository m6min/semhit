"""Deterministic offline embedder for unit tests and local demos."""

from __future__ import annotations

import hashlib
import math
import re

_TOKEN_RE = re.compile(r"[a-zA-Z0-9çğıöşüÇĞİÖŞÜ]+")


class DeterministicToyEmbedder:
    """Hash-based bag-of-words embedder requiring no network or ML runtime.

    Maps each token to a stable bucket in a fixed-size vector and L2-normalizes
    the result so queries sharing words produce high cosine similarity.
    """

    def __init__(self, dimension: int = 64, model_id: str = "toy-hash-v1") -> None:
        if dimension <= 0:
            raise ValueError("dimension must be > 0")
        self._dimension = dimension
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed(self, text: str) -> list[float]:
        """Return an L2-normalized deterministic vector for the input text."""
        vec = [0.0] * self._dimension
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dimension
            # Use a separate byte for sign to reduce hash collisions canceling out
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]
