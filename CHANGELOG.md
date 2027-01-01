# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial project structure, packaging (`pyproject.toml`), Docker Compose (`pgvector:pg16`), pre-commit hooks, and CI workflow.
- Phase 1 core engine: data models (`models.py`), `CacheStore` and `Embedder` protocols, bilingual `EN`/`TR` query normalizer (`normalizer.py`), L0 in-memory TTL-LRU (`l0_lru.py`), async `Singleflight` (`singleflight.py`), `InMemoryStore`, `DeterministicToyEmbedder`, metrics collector, and fail-open `SemanticCache` orchestrator with full unit tests.
