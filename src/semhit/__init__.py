"""semhit: Safe and observable semantic cache for RAG pipelines."""

from semhit.cache import SemanticCache
from semhit.config import CacheConfig
from semhit.models import CacheHit, CacheMode, CacheResponse, CacheStats, GuardResult, HitSource

__version__ = "0.1.0"

__all__ = [
    "CacheConfig",
    "CacheHit",
    "CacheMode",
    "CacheResponse",
    "CacheStats",
    "GuardResult",
    "HitSource",
    "SemanticCache",
    "__version__",
]
