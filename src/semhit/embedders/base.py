"""Embedder protocol definition."""

from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    """Interface for text embedding backends."""

    @property
    def model_id(self) -> str:
        """Unique identifier for the embedding model."""
        ...

    @property
    def dimension(self) -> int:
        """Output vector dimension."""
        ...

    async def embed(self, text: str) -> list[float]:
        """Return an embedding vector for the given text."""
        ...
