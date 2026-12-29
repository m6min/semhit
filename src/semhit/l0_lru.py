"""In-memory L0 exact cache with TTL expiration and LRU eviction."""

from __future__ import annotations

from collections import OrderedDict
from datetime import UTC, datetime

from semhit.stores.base import CacheEntry

# Composite key matching the unique index in PostgreSQL:
# (namespace, model_id, prompt_version, context_key, key_hash)
L0Key = tuple[str, str, str, str, str]


class L0LRUCache:
    """Fast in-process exact cache backed by OrderedDict."""

    def __init__(self, max_size: int = 512) -> None:
        if max_size < 0:
            raise ValueError("max_size must be >= 0")
        self._max_size = max_size
        self._items: OrderedDict[L0Key, CacheEntry] = OrderedDict()

    @staticmethod
    def make_key(
        *,
        namespace: str,
        model_id: str,
        prompt_version: str,
        context_key: str,
        key_hash: str,
    ) -> L0Key:
        """Build the composite lookup key for an entry."""
        return (namespace, model_id, prompt_version, context_key, key_hash)

    def get(self, key: L0Key) -> CacheEntry | None:
        """Return an unexpired entry and mark it as recently used, or None"""
        if key not in self._items:
            return None

        # lazy ttl expiration
        if self._items[key].expires_at <= datetime.now(UTC):
            self._items.pop(key)
            return None
        else:
            self._items.move_to_end(key)
        return self._items[key]

    def put(self, key: L0Key, entry: CacheEntry) -> None:
        """Insert or update an entry and evict the least recently used if full."""
        if self._max_size == 0:
            return None
        self._items[key] = entry
        self._items.move_to_end(key)
        if len(self._items) > self._max_size:
            self._items.popitem(last=False)

    def invalidate(
        self,
        *,
        namespace: str | None = None,
        context_key: str | None = None,
        tags: list[str] | None = None,
    ) -> int:
        """Remove entries matching the given filters and return count removed."""
        tag_set = set(tags) if tags else None
        to_delete: list[L0Key] = []

        for key, entry in self._items.items():
            if namespace is not None and entry.namespace != namespace:
                continue
            if context_key is not None and entry.context_key != context_key:
                continue
            if tag_set is not None and not (tag_set & set(entry.tags)):
                continue
            to_delete.append(key)

        for key in to_delete:
            del self._items[key]
        return len(to_delete)

    def clear(self) -> None:
        """Remove all entries from the L0 cache."""
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)
