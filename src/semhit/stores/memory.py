"""In-memory reference CacheStore requiring no database or Docker."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime

from semhit.stores.base import CacheEntry, SearchCandidate

_StoreKey = tuple[str, str, str, str, str]


@dataclass
class _StoredRecord:
    entry: CacheEntry
    embedding: list[float] | None


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors without numpy"""
    if (len(a) != len(b)) or not (b and a):
        raise ValueError
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return 0.0 if norm_a == 0.0 or norm_b == 0.0 else dot / (norm_a * norm_b)


class InMemoryStore:
    """In-memory implementation of the CacheStore protocol."""

    def __init__(self) -> None:
        self._records: dict[_StoreKey, _StoredRecord] = {}

    @staticmethod
    def _make_key(
        *,
        namespace: str,
        model_id: str,
        prompt_version: str,
        context_key: str,
        key_hash: str,
    ) -> _StoreKey:
        return (namespace, model_id, prompt_version, context_key, key_hash)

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
        key = self._make_key(
            namespace=namespace,
            model_id=model_id,
            prompt_version=prompt_version,
            context_key=context_key,
            key_hash=key_hash,
        )
        record = self._records.get(key)
        if record is None:
            return None
        if record.entry.expires_at <= datetime.now(UTC):
            del self._records[key]
            return None
        return record.entry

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
        if top_k <= 0:
            return []
        now = datetime.now(UTC)
        candidates: list[SearchCandidate] = []

        target_scope = (namespace, model_id, prompt_version, context_key)
        for rec in self._records.values():
            entry = rec.entry
            if rec.embedding is None or entry.expires_at <= now:
                continue
            if (
                entry.namespace,
                entry.model_id,
                entry.prompt_version,
                entry.context_key,
            ) != target_scope:
                continue
            sim = _cosine_similarity(query_embedding, rec.embedding)
            candidates.append(SearchCandidate(entry=rec.entry, similarity=sim))

        candidates.sort(key=lambda k: k.similarity, reverse=True)
        return candidates[:top_k]

    async def upsert(
        self,
        entry: CacheEntry,
        query_embedding: list[float] | None = None,
    ) -> None:
        """Insert or update a cache entry and its optional embedding."""
        key = self._make_key(
            namespace=entry.namespace,
            model_id=entry.model_id,
            prompt_version=entry.prompt_version,
            context_key=entry.context_key,
            key_hash=entry.key_hash,
        )
        self._records[key] = _StoredRecord(
            entry=entry,
            embedding=list(query_embedding) if query_embedding is not None else None,
        )

    async def invalidate(
        self,
        *,
        namespace: str | None = None,
        context_key: str | None = None,
        tags: list[str] | None = None,
    ) -> int:
        """Delete matching entries and return the number of removed records."""
        tag_set = set(tags) if tags else None
        to_delete: list[_StoreKey] = []

        for key, record in self._records.items():
            entry = record.entry
            if namespace is not None and entry.namespace != namespace:
                continue
            if context_key is not None and entry.context_key != context_key:
                continue
            if tag_set is not None and not (tag_set & set(entry.tags)):
                continue
            to_delete.append(key)

        for key in to_delete:
            del self._records[key]
        return len(to_delete)

    async def close(self) -> None:
        """No-op for in-memory storage."""
        return None
