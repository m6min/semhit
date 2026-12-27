"""Unit tests for query normalization and exact-key hashing."""

from __future__ import annotations

from semhit.normalizer import build_exact_key, normalize_query, normalize_scope_value


def test_normalize_query_basic_english() -> None:
    raw = "   Build a   Pricing\tTable\nwith 3 tiers???  "
    assert normalize_query(raw, lang="en") == "build a pricing table with 3 tiers"


def test_normalize_query_preserves_internal_punctuation() -> None:
    raw = "How to use node.js v20.1, please?!"
    assert normalize_query(raw, lang="en") == "how to use node.js v20.1, please"


def test_normalize_query_nfkc_unicode() -> None:
    # Fullwidth letters and the 'fi' ligature should fold to standard ASCII.
    raw = "ＡＢＣ ﬁle?"
    assert normalize_query(raw, lang="en") == "abc file"


def test_normalize_query_turkish_dotted_and_dotless_i() -> None:
    # Standard Python "İ".lower() produces "i\u0307", which breaks exact matching.
    upper_tr = normalize_query("İPTAL BUTONU OLMAYAN FORM?", lang="tr")
    lower_tr = normalize_query("iptal butonu olmayan form", lang="tr")
    assert upper_tr == "iptal butonu olmayan form"
    assert "\u0307" not in upper_tr
    assert build_exact_key(upper_tr) == build_exact_key(lower_tr)

    # Dotless uppercase 'I' must become dotless lowercase 'ı' in Turkish.
    assert normalize_query("IŞIK", lang="tr") == "ışık"


def test_normalize_query_edge_empty_and_punctuation_only() -> None:
    assert normalize_query("") == ""
    assert normalize_query("   \t\n  ") == ""
    assert normalize_query("???!!!") == ""


def test_build_exact_key_deterministic_sha256() -> None:
    key1 = build_exact_key("build a navbar")
    key2 = build_exact_key("build a navbar")
    key3 = build_exact_key("build a footer")

    assert key1 == key2
    assert key1 != key3
    assert len(key1) == 64
    assert all(ch in "0123456789abcdef" for ch in key1)


def test_normalize_scope_value() -> None:
    assert normalize_scope_value(None) == ""
    assert normalize_scope_value("  ") == ""
    assert normalize_scope_value("  prod-v1  ") == "prod-v1"
