from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

CacheMode = Literal["active", "shadow", "exact_only"]
HitSource = Literal["exact", "semantic"]


@dataclass
class CacheResponse:
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the response to a JSON compatible dictionary."""
        return {
            "answer": self.answer,
            "sources": list(self.sources),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CacheResponse:
        """Create a CacheResponse from a dictionary."""
        return cls(
            answer=str(data["answer"]),
            sources=list(data.get("sources") or []),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class CacheHit:
    response: CacheResponse
    source: HitSource
    similarity: float
    matched_query: str
    key_hash: str
    age_seconds: float


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    reason: str | None = None


@dataclass
class CacheStats:
    exact_hits: int = 0
    semantic_hits: int = 0
    shadow_hits: int = 0
    misses: int = 0
    guard_rejections: dict[str, int] = field(default_factory=dict)
    singleflight_coalesced: int = 0
    errors_fail_open: int = 0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
