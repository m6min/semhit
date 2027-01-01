"""Main SemanticCache orchestrator combining L0, Singleflight, Store, and Embedder."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from semhit.config import CacheConfig
from semhit.embedders.base import Embedder
from semhit.l0_lru import L0LRUCache
from semhit.metrics import MetricsCollector
from semhit.models import CacheHit, CacheResponse, CacheStats, HitSource
from semhit.normalizer import build_exact_key, normalize_query, normalize_scope_value
from semhit.singleflight import Singleflight
from semhit.stores.base import CacheEntry, CacheStore

logger = logging.getLogger(__name__)


def _build_response_hash(response: CacheResponse) -> str:
    """Compute a stable SHA-256 hash of a CacheResponse payload."""
    payload = json.dumps(response.to_dict(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SemanticCache:
    """Async, fail-open semantic cache with L0 LRU and singleflight coalescing."""

    def __init__(
        self,
        store: CacheStore,
        embedder: Embedder,
        config: CacheConfig | None = None,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._config = config or CacheConfig()
        self._l0 = L0LRUCache(max_size=self._config.l0_max_size)
        self._singleflight = Singleflight()
        self._metrics = MetricsCollector()

    @property
    def config(self) -> CacheConfig:
        return self._config

    def _entry_to_hit(
        self,
        entry: CacheEntry,
        *,
        source: HitSource,
        similarity: float,
    ) -> CacheHit:
        age = max(0.0, (datetime.now(UTC) - entry.created_at).total_seconds())
        return CacheHit(
            response=entry.response,
            source=source,
            similarity=similarity,
            matched_query=entry.query_text,
            key_hash=entry.key_hash,
            age_seconds=age,
        )

    async def lookup(
        self,
        query: str,
        *,
        context_key: str | None = None,
    ) -> CacheHit | None:
        """Look up a query across L0 exact, store exact, and semantic search."""
        start = time.perf_counter()
        norm_q = normalize_query(query, lang=self._config.lang)
        key_hash = build_exact_key(norm_q)
        ctx = normalize_scope_value(context_key)
        l0_key = L0LRUCache.make_key(
            namespace=self._config.namespace,
            model_id=self._embedder.model_id,
            prompt_version=self._config.prompt_version,
            context_key=ctx,
            key_hash=key_hash,
        )

        try:
            entry = self._l0.get(l0_key)
            if entry:
                self._metrics.exact_hits += 1
                return self._entry_to_hit(entry, source="exact", similarity=1.0)

            entry = await self._store.get_exact(
                namespace=self._config.namespace,
                model_id=self._embedder.model_id,
                prompt_version=self._config.prompt_version,
                context_key=ctx,
                key_hash=key_hash,
            )
            if entry:
                self._l0.put(l0_key, entry=entry)
                self._metrics.exact_hits += 1
                return self._entry_to_hit(entry=entry, source="exact", similarity=1.0)

            if self._config.mode != "exact_only":
                vec = await self._embedder.embed(norm_q)
                candidates = await self._store.search_semantic(
                    namespace=self._config.namespace,
                    model_id=self._embedder.model_id,
                    prompt_version=self._config.prompt_version,
                    context_key=ctx,
                    query_embedding=vec,
                    top_k=self._config.top_k,
                )
                if candidates and candidates[0].similarity >= self._config.threshold:
                    self._metrics.semantic_hits += 1
                    return self._entry_to_hit(
                        candidates[0].entry,
                        source="semantic",
                        similarity=candidates[0].similarity,
                    )
            self._metrics.misses += 1
            return None
        except Exception as exc:
            if not self._config.fail_open:
                raise
            self._metrics.errors_fail_open += 1
            logger.warning("semhit lookup failed (fail-open): %s", exc)
            return None
        finally:
            self._metrics.record_latency((time.perf_counter() - start) * 1000.0)

    async def store(
        self,
        query: str,
        response: CacheResponse,
        *,
        context_key: str | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        ttl_seconds: float | None = None,
    ) -> None:
        """Store a response in both the backing store and L0 cache."""
        norm_q = normalize_query(query, lang=self._config.lang)
        key_hash = build_exact_key(norm_q)
        ctx = normalize_scope_value(context_key)
        ttl = ttl_seconds if ttl_seconds is not None else self._config.ttl_seconds
        now = datetime.now(UTC)

        entry = CacheEntry(
            namespace=self._config.namespace,
            model_id=self._embedder.model_id,
            prompt_version=self._config.prompt_version,
            context_key=ctx,
            key_hash=key_hash,
            response_hash=_build_response_hash(response),
            query_text=query,
            response=response,
            created_at=now,
            expires_at=now + timedelta(seconds=ttl),
            tags=list(tags) if tags else [],
            metadata=dict(metadata) if metadata else {},
        )

        l0_key = L0LRUCache.make_key(
            namespace=entry.namespace,
            model_id=entry.model_id,
            prompt_version=entry.prompt_version,
            context_key=entry.context_key,
            key_hash=entry.key_hash,
        )

        try:
            vec: list[float] | None = None
            if self._config.mode != "exact_only":
                vec = await self._embedder.embed(norm_q)
            await self._store.upsert(entry, query_embedding=vec)
            self._l0.put(l0_key, entry)
        except Exception as exc:
            if not self._config.fail_open:
                raise
            self._metrics.errors_fail_open += 1
            logger.warning("semhit store failed (fail-open): %s", exc)

    async def get_or_compute(
        self,
        query: str,
        compute_fn: Callable[[], Awaitable[CacheResponse]],
        *,
        context_key: str | None = None,
        cacheable: bool = True,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        ttl_seconds: float | None = None,
    ) -> CacheResponse:
        """Return a cached response or compute, store, and coalesce concurrent calls."""
        if not cacheable:
            return await compute_fn()
        norm_q = normalize_query(query, lang=self._config.lang)
        key_hash = build_exact_key(norm_q)
        ctx = normalize_scope_value(context_key)
        flight_key = (
            self._config.namespace,
            self._embedder.model_id,
            self._config.prompt_version,
            ctx,
            key_hash,
        )

        async def _resolve() -> CacheResponse:
            hit = await self.lookup(query, context_key=context_key)
            if hit is not None:
                return hit.response
            response = await compute_fn()
            await self.store(
                query,
                response,
                context_key=context_key,
                tags=tags,
                metadata=metadata,
                ttl_seconds=ttl_seconds,
            )
            return response

        response, coalesced = await self._singleflight.do(flight_key, _resolve)
        if coalesced:
            self._metrics.singleflight_coalesced += 1
        return response

    async def invalidate(
        self,
        *,
        namespace: str | None = None,
        context_key: str | None = None,
        tags: list[str] | None = None,
    ) -> int:
        """Invalidate matching entries from both L0 and the backing store."""
        ctx = normalize_scope_value(context_key) if context_key is not None else None
        self._l0.invalidate(namespace=namespace, context_key=ctx, tags=tags)
        return await self._store.invalidate(namespace=namespace, context_key=ctx, tags=tags)

    def stats(self) -> CacheStats:
        """Return a snapshot of current cache statistics."""
        return self._metrics.snapshot()

    async def close(self) -> None:
        """Close the underlying store and clear L0."""
        self._l0.clear()
        await self._store.close()
