"""Unit tests for InMemoryStore and DeterministicToyEmbedder."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

from semhit.embedders.toy import DeterministicToyEmbedder
from semhit.models import CacheResponse
from semhit.stores.base import CacheEntry
from semhit.stores.memory import InMemoryStore, _cosine_similarity


def _make_entry(
    key_hash: str,
    *,
    namespace: str = "default",
    model_id: str = "toy-hash-v1",
    prompt_version: str = "v1",
    context_key: str = "",
    tags: list[str] | None = None,
    ttl_seconds: float = 60.0,
) -> CacheEntry:
    now = datetime.now(UTC)
    return CacheEntry(
        namespace=namespace,
        model_id=model_id,
        prompt_version=prompt_version,
        context_key=context_key,
        key_hash=key_hash,
        response_hash=f"resp-{key_hash}",
        query_text=f"query-{key_hash}",
        response=CacheResponse(answer=f"answer-{key_hash}"),
        created_at=now,
        expires_at=now + timedelta(seconds=ttl_seconds),
        tags=tags or [],
    )


def test_cosine_similarity_cases() -> None:
    assert _cosine_similarity([2.0, 0.0], [5.0, 0.0]) == pytest.approx(1.0)
    assert _cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert _cosine_similarity([1.0, 2.0], [-1.0, -2.0]) == pytest.approx(-1.0)
    assert _cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0

    with pytest.raises(ValueError):
        _cosine_similarity([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        _cosine_similarity([], [])


async def test_memory_store_exact_and_ttl() -> None:
    store = InMemoryStore()
    entry = _make_entry("k1")
    await store.upsert(entry)

    found = await store.get_exact(
        namespace="default",
        model_id="toy-hash-v1",
        prompt_version="v1",
        context_key="",
        key_hash="k1",
    )
    assert found is entry

    expired = _make_entry("old", ttl_seconds=-1.0)
    await store.upsert(expired)
    assert (
        await store.get_exact(
            namespace="default",
            model_id="toy-hash-v1",
            prompt_version="v1",
            context_key="",
            key_hash="old",
        )
        is None
    )


async def test_memory_store_semantic_search_ordering_and_scope() -> None:
    store = InMemoryStore()

    await store.upsert(_make_entry("best"), query_embedding=[1.0, 0.0])
    await store.upsert(_make_entry("mid"), query_embedding=[0.7, 0.7])
    await store.upsert(_make_entry("low"), query_embedding=[0.0, 1.0])
    # Should be excluded: no embedding, expired, or different scope.
    await store.upsert(_make_entry("no-vec"), query_embedding=None)
    await store.upsert(_make_entry("expired", ttl_seconds=-5.0), query_embedding=[1.0, 0.0])
    await store.upsert(_make_entry("other-ns", namespace="other"), query_embedding=[1.0, 0.0])
    await store.upsert(_make_entry("other-ctx", context_key="ctx-2"), query_embedding=[1.0, 0.0])

    results = await store.search_semantic(
        namespace="default",
        model_id="toy-hash-v1",
        prompt_version="v1",
        context_key="",
        query_embedding=[1.0, 0.0],
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].entry.key_hash == "best"
    assert results[0].similarity == pytest.approx(1.0)
    assert results[1].entry.key_hash == "mid"
    assert results[1].similarity > 0.7


async def test_memory_store_invalidate() -> None:
    store = InMemoryStore()
    await store.upsert(_make_entry("k1", namespace="docs", tags=["pricing"]))
    await store.upsert(_make_entry("k2", namespace="docs", tags=["faq"]))

    removed = await store.invalidate(namespace="docs", tags=["pricing"])
    assert removed == 1
    assert (
        await store.get_exact(
            namespace="docs",
            model_id="toy-hash-v1",
            prompt_version="v1",
            context_key="",
            key_hash="k1",
        )
        is None
    )
    assert (
        await store.get_exact(
            namespace="docs",
            model_id="toy-hash-v1",
            prompt_version="v1",
            context_key="",
            key_hash="k2",
        )
        is not None
    )


async def test_toy_embedder_deterministic_and_normalized() -> None:
    embedder = DeterministicToyEmbedder(dimension=64)
    v1 = await embedder.embed("build a pricing table with 3 tiers")
    v2 = await embedder.embed("build a pricing table with 3 tiers")
    v_similar = await embedder.embed("build a pricing table with 3 columns")
    v_unrelated = await embedder.embed("kubernetes pod crashloopbackoff")

    assert v1 == v2
    assert len(v1) == 64
    assert math.sqrt(sum(x * x for x in v1)) == pytest.approx(1.0)
    assert _cosine_similarity(v1, v_similar) > _cosine_similarity(v1, v_unrelated)
