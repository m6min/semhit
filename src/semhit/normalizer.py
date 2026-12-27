"""Query text normalization and deterministic exact-key hashing."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Literal

Language = Literal["en", "tr", "auto"]

# Regex helpers for collapsing whitespace and trimming trailing punctuation.
_WHITESPACE_RE = re.compile(r"\s+")
_TRAILING_PUNCT_RE = re.compile(r"[?!.,;:]+$")

# Turkish uppercase dotted/dotless I characters that Python's .lower() mishandles.
_TR_UPPER_MAP = str.maketrans({"İ": "i", "I": "ı"})


def normalize_query(text: str, lang: Language = "en") -> str:
    """Normalize a query string for exact matching and stable hashing.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.strip()
    if lang != "en":
        text = text.translate(_TR_UPPER_MAP)
    text = text.lower()
    text = _WHITESPACE_RE.sub(" ", text)
    text = _TRAILING_PUNCT_RE.sub("", text)
    return text.strip()


def build_exact_key(normalized_query: str) -> str:
    """Return a deterministic SHA-256 hex digest for a normalized query."""
    get_bytes = normalized_query.encode("utf-8")
    return hashlib.sha256(get_bytes).hexdigest()


def normalize_scope_value(value: str | None) -> str:
    """Standardize optional scope fields so None becomes an empty string."""
    return "" if value is None else value.strip()
