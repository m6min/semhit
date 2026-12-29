"""Unit tests for the L0 in-memory TTL-LRU cache."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from semhit.l0_lru import L0LRUCache
from semhit.models import CacheResponse
from semhit.stores.base import CacheEntry


def _make_entry(
    key_hash: str,
    *,
    namespace: str = "default",
    context_key: str = "",
    tags: list[str] | None = None,
    ttl_seconds: float = 60.0,
) -> CacheEntry:
    now = datetime.now(UTC)
    return CacheEntry(
        namespace=namespace,
        model_id="bge-small",
        prompt_version="v1",
        context_key=context_key,
        key_hash=key_hash,
        response_hash="resp-hash",
        query_text=f"query-{key_hash}",
        response=CacheResponse(answer=f"answer-{key_hash}"),
        created_at=now,
        expires_at=now + timedelta(seconds=ttl_seconds),
        tags=tags or [],
    )


def test_put_and_get_hit_and_miss() -> None:
    cache = L0LRUCache(max_size=4)
    entry = _make_entry("k1")
    key = L0LRUCache.make_key(
        namespace="default",
        model_id="bge-small",
        prompt_version="v1",
        context_key="",
        key_hash="k1",
    )

    assert cache.get(key) is None
    cache.put(key, entry)
    assert cache.get(key) is entry
    assert len(cache) == 1


def test_lru_eviction_order() -> None:
    cache = L0LRUCache(max_size=2)
    k1 = L0LRUCache.make_key(
        namespace="default", model_id="m", prompt_version="v1", context_key="", key_hash="k1"
    )
    k2 = L0LRUCache.make_key(
        namespace="default", model_id="m", prompt_version="v1", context_key="", key_hash="k2"
    )
    k3 = L0LRUCache.make_key(
        namespace="default", model_id="m", prompt_version="v1", context_key="", key_hash="k3"
    )

    cache.put(k1, _make_entry("k1"))
    cache.put(k2, _make_entry("k2"))
    # Access k1 so k2 becomes the least recently used.
    assert cache.get(k1) is not None

    cache.put(k3, _make_entry("k3"))
    assert len(cache) == 2
    assert cache.get(k2) is None
    assert cache.get(k1) is not None
    assert cache.get(k3) is not None


def test_put_update_refreshes_recency() -> None:
    cache = L0LRUCache(max_size=2)
    k1 = L0LRUCache.make_key(
        namespace="default", model_id="m", prompt_version="v1", context_key="", key_hash="k1"
    )
    k2 = L0LRUCache.make_key(
        namespace="default", model_id="m", prompt_version="v1", context_key="", key_hash="k2"
    )
    k3 = L0LRUCache.make_key(
        namespace="default", model_id="m", prompt_version="v1", context_key="", key_hash="k3"
    )

    cache.put(k1, _make_entry("k1"))
    cache.put(k2, _make_entry("k2"))
    # Updating k1 should mark it as most recently used, so k2 gets evicted next.
    updated_k1 = _make_entry("k1")
    cache.put(k1, updated_k1)
    cache.put(k3, _make_entry("k3"))

    assert cache.get(k1) is updated_k1
    assert cache.get(k2) is None
    assert cache.get(k3) is not None


def test_lazy_ttl_expiration() -> None:
    cache = L0LRUCache(max_size=4)
    k_expired = L0LRUCache.make_key(
        namespace="default", model_id="m", prompt_version="v1", context_key="", key_hash="old"
    )
    cache.put(k_expired, _make_entry("old", ttl_seconds=-1.0))

    assert len(cache) == 1
    assert cache.get(k_expired) is None
    assert len(cache) == 0


def test_zero_and_negative_max_size() -> None:
    with pytest.raises(ValueError):
        L0LRUCache(max_size=-1)

    disabled = L0LRUCache(max_size=0)
    k1 = L0LRUCache.make_key(
        namespace="default", model_id="m", prompt_version="v1", context_key="", key_hash="k1"
    )
    disabled.put(k1, _make_entry("k1"))
    assert len(disabled) == 0
    assert disabled.get(k1) is None


def test_invalidate_by_namespace_context_and_tags() -> None:
    cache = L0LRUCache(max_size=10)
    k1 = L0LRUCache.make_key(
        namespace="docs", model_id="m", prompt_version="v1", context_key="c1", key_hash="k1"
    )
    k2 = L0LRUCache.make_key(
        namespace="docs", model_id="m", prompt_version="v1", context_key="c2", key_hash="k2"
    )
    k3 = L0LRUCache.make_key(
        namespace="chat", model_id="m", prompt_version="v1", context_key="c1", key_hash="k3"
    )

    cache.put(k1, _make_entry("k1", namespace="docs", context_key="c1", tags=["pricing"]))
    cache.put(k2, _make_entry("k2", namespace="docs", context_key="c2", tags=["faq"]))
    cache.put(k3, _make_entry("k3", namespace="chat", context_key="c1", tags=["pricing"]))

    removed = cache.invalidate(namespace="docs", tags=["pricing"])
    assert removed == 1
    assert cache.get(k1) is None
    assert cache.get(k2) is not None
    assert cache.get(k3) is not None

    removed_all_c1 = cache.invalidate(context_key="c1")
    assert removed_all_c1 == 1
    assert cache.get(k3) is None
