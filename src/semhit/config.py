"""Configuration model and validation for SemanticCache."""

from __future__ import annotations

from dataclasses import dataclass

from semhit.models import CacheMode
from semhit.normalizer import Language


@dataclass(frozen=True)
class CacheConfig:
    """Validated runtime settings for SemanticCache."""

    namespace: str = "default"
    prompt_version: str = "v1"
    mode: CacheMode = "active"
    lang: Language = "en"
    threshold: float = 0.92
    ttl_seconds: float = 3600.0
    l0_max_size: int = 512
    top_k: int = 3
    fail_open: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError("threshold must be in (0.0, 1.0]")
        if self.ttl_seconds <= 0.0:
            raise ValueError("ttl_seconds must be > 0")
        if self.l0_max_size < 0:
            raise ValueError("l0_max_size must be >= 0")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
