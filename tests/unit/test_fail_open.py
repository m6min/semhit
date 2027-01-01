"""Unit tests for SemanticCache end-to-end flow and fail-open behavior."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from semhit.cache import SemanticCache
from semhit.config import CacheConfig
from semhit.embedders.toy import DeterministicToyEmbedder
from semhit.models import CacheResponse
from semhit.stores.base import CacheEntry, SearchCandidate
from semhit.stores.memory import InMemoryStore


class _BrokenStore:
    """Store stub that raises on every backend operation."""

    async def get_exact(self, **kwargs: Any) -> CacheEntry | None:
        raise ConnectionError("database unreachable")

    async def search_semantic(self, **kwargs: Any) -> list[SearchCandidate]:
        raise ConnectionError("database unreachable")

    async def upsert(
        self, entry: CacheEntry, query_embedding: list[float] | None = None
    ) -> None:
        raise ConnectionError("database unreachable")

    async def invalidate(self, **kwargs: Any) -> int:
        raise ConnectionError("database unreachable")

    async def close(self) -> None:
        return None


class _BrokenEmbedder:
    """Embedder stub that raises on embed()."""

    @property
    def model_id(self) -> str:
        return "broken-embedder"

    @property
    def dimension(self) -> int:
        return 8

    async def embed(self, text: str) -> list[float]:
        raise RuntimeError("onnx runtime crashed")


async def test_fail_open_returns_none_and_runs_compute_fn() -> None:
    cache = SemanticCache(
        store=_BrokenStore(),
        embedder=DeterministicToyEmbedder(),
        config=CacheConfig(fail_open=True),
    )

    hit = await cache.lookup("build a pricing table")
    assert hit is None
    assert cache.stats().errors_fail_open == 1

    calls = 0

    async def compute() -> CacheResponse:
        nonlocal calls
        calls += 1
        return CacheResponse(answer="fresh-from-llm")

    resp = await cache.get_or_compute("build a pricing table", compute)
    assert resp.answer == "fresh-from-llm"
    assert calls == 1
    # Lookup and store both failed open during get_or_compute.
    assert cache.stats().errors_fail_open == 3


async def test_fail_open_with_broken_embedder() -> None:
    cache = SemanticCache(
        store=InMemoryStore(),
        embedder=_BrokenEmbedder(),
        config=CacheConfig(fail_open=True),
    )

    assert await cache.lookup("hello world") is None
    assert cache.stats().errors_fail_open == 1


async def test_fail_closed_propagates_backend_error() -> None:
    cache = SemanticCache(
        store=_BrokenStore(),
        embedder=DeterministicToyEmbedder(),
        config=CacheConfig(fail_open=False),
    )

    with pytest.raises(ConnectionError, match="database unreachable"):
        await cache.lookup("build a pricing table")


async def test_get_or_compute_exact_semantic_and_singleflight() -> None:
    store = InMemoryStore()
    embedder = DeterministicToyEmbedder(dimension=64)
    cache = SemanticCache(
        store=store,
        embedder=embedder,
        config=CacheConfig(threshold=0.75, l0_max_size=16),
    )

    calls = 0

    async def compute() -> CacheResponse:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.02)
        return CacheResponse(answer="pricing-html")

    # 10 concurrent identical queries -> single LLM call via singleflight.
    responses = await asyncio.gather(
        *(cache.get_or_compute("Build a pricing table with 3 tiers", compute) for _ in range(10))
    )
    assert calls == 1
    assert all(r.answer == "pricing-html" for r in responses)
    assert cache.stats().singleflight_coalesced == 9

    # Normalized exact hit served from L0.
    exact_hit = await cache.lookup("  build a pricing table with 3 tiers??? ")
    assert exact_hit is not None
    assert exact_hit.source == "exact"
    assert exact_hit.similarity == 1.0

    # Paraphrase sharing most words hits semantically.
    sem_hit = await cache.lookup("build a pricing table with 3 tiers please")
    assert sem_hit is not None
    assert sem_hit.source == "semantic"
    assert sem_hit.similarity >= 0.75


async def test_cacheable_false_bypasses_cache() -> None:
    cache = SemanticCache(
        store=InMemoryStore(),
        embedder=DeterministicToyEmbedder(),
    )
    calls = 0

    async def compute() -> CacheResponse:
        nonlocal calls
        calls += 1
        return CacheResponse(answer=f"edit-{calls}")

    r1 = await cache.get_or_compute("edit my html", compute, cacheable=False)
    r2 = await cache.get_or_compute("edit my html", compute, cacheable=False)
    assert r1.answer == "edit-1"
    assert r2.answer == "edit-2"
    assert calls == 2
    assert await cache.lookup("edit my html") is None
