"""Cache store protocol and entry models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from semhit.models import CacheResponse


@dataclass
class CacheEntry:
    """Single cached record stored in a backend."""

    namespace: str
    model_id: str
    prompt_version: str
    context_key: str
    key_hash: str
    response_hash: str
    query_text: str
    response: CacheResponse
    created_at: datetime
    expires_at: datetime
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchCandidate:
    """Semantic search match paired with its cosine similarity score."""

    entry: CacheEntry
    similarity: float


class CacheStore(Protocol):
    """Interface for exact and semantic cache storage backends."""

    async def get_exact(
        self,
        *,
        namespace: str,
        model_id: str,
        prompt_version: str,
        context_key: str,
        key_hash: str,
    ) -> CacheEntry | None:
        """Fetch an unexpired exact match by scope and key hash."""
        ...

    async def search_semantic(
        self,
        *,
        namespace: str,
        model_id: str,
        prompt_version: str,
        context_key: str,
        query_embedding: list[float],
        top_k: int = 3,
    ) -> list[SearchCandidate]:
        """Return top-k unexpired candidates ordered by similarity descending."""
        ...

    async def upsert(
        self,
        entry: CacheEntry,
        query_embedding: list[float] | None = None,
    ) -> None:
        """Insert or update a cache entry and its optional embedding."""
        ...

    async def invalidate(
        self,
        *,
        namespace: str | None = None,
        context_key: str | None = None,
        tags: list[str] | None = None,
    ) -> int:
        """Delete matching entries and return the number of removed records."""
        ...

    async def close(self) -> None:
        """Release any underlying backend resources."""
        ...
