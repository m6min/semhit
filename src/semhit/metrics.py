"""In-memory metrics counters and lookup latency percentile tracking."""

from __future__ import annotations

from collections import deque

from semhit.models import CacheStats


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute nearest-rank percentile from a sorted non-empty list."""
    if not sorted_values:
        return 0.0
    idx = max(0, min(len(sorted_values) - 1, int(round((pct / 100.0) * (len(sorted_values) - 1)))))
    return sorted_values[idx]


class MetricsCollector:
    """Tracks cache hits, misses, guard rejections, errors, and lookup latency."""

    def __init__(self, latency_window: int = 1000) -> None:
        self.exact_hits: int = 0
        self.semantic_hits: int = 0
        self.shadow_hits: int = 0
        self.misses: int = 0
        self.guard_rejections: dict[str, int] = {}
        self.singleflight_coalesced: int = 0
        self.errors_fail_open: int = 0
        self._latencies_ms: deque[float] = deque(maxlen=latency_window)

    def record_latency(self, duration_ms: float) -> None:
        """Record a single lookup duration in milliseconds."""
        self._latencies_ms.append(duration_ms)

    def record_guard_rejection(self, reason: str) -> None:
        """Increment the counter for a specific ConstraintGuard rejection reason."""
        self.guard_rejections[reason] = self.guard_rejections.get(reason, 0) + 1

    def snapshot(self) -> CacheStats:
        """Return a point-in-time CacheStats copy with p50 and p95 latencies."""
        ordered = sorted(self._latencies_ms)
        return CacheStats(
            exact_hits=self.exact_hits,
            semantic_hits=self.semantic_hits,
            shadow_hits=self.shadow_hits,
            misses=self.misses,
            guard_rejections=dict(self.guard_rejections),
            singleflight_coalesced=self.singleflight_coalesced,
            errors_fail_open=self.errors_fail_open,
            latency_p50_ms=_percentile(ordered, 50.0),
            latency_p95_ms=_percentile(ordered, 95.0),
        )
