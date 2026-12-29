"""Unit tests for async Singleflight coalescing."""

from __future__ import annotations

import asyncio

import pytest

from semhit.singleflight import Singleflight


async def test_singleflight_coalesces_20_concurrent_callers() -> None:
    sf = Singleflight()
    call_count = 0

    async def compute() -> str:
        nonlocal call_count
        call_count += 1
        await asyncio.sleep(0.05)
        return "llm-response"

    results = await asyncio.gather(*(sf.do("same-key", compute) for _ in range(20)))

    assert call_count == 1
    assert sf.in_flight_count == 0
    values = [value for value, _ in results]
    coalesced_flags = [coalesced for _, coalesced in results]
    assert all(v == "llm-response" for v in values)
    assert coalesced_flags.count(False) == 1
    assert coalesced_flags.count(True) == 19


async def test_singleflight_runs_different_keys_independently() -> None:
    sf = Singleflight()
    call_count = 0

    async def compute(label: str) -> str:
        nonlocal call_count
        call_count += 1
        await asyncio.sleep(0.02)
        return f"resp-{label}"

    (r1, c1), (r2, c2) = await asyncio.gather(
        sf.do("key-a", lambda: compute("a")),
        sf.do("key-b", lambda: compute("b")),
    )

    assert call_count == 2
    assert (r1, c1) == ("resp-a", False)
    assert (r2, c2) == ("resp-b", False)
    assert sf.in_flight_count == 0


async def test_singleflight_propagates_error_without_deadlock() -> None:
    sf = Singleflight()
    attempts = 0

    async def failing_compute() -> str:
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(0.02)
        raise RuntimeError("upstream LLM timeout")

    outcomes = await asyncio.gather(
        *(sf.do("bad-key", failing_compute) for _ in range(5)),
        return_exceptions=True,
    )

    assert attempts == 1
    assert sf.in_flight_count == 0
    assert all(isinstance(o, RuntimeError) for o in outcomes)

    # A subsequent call with the same key must succeed (no stuck in-flight entry).
    async def recovered_compute() -> str:
        return "ok"

    value, coalesced = await sf.do("bad-key", recovered_compute)
    assert value == "ok"
    assert coalesced is False


async def test_singleflight_single_caller_error_cleans_up() -> None:
    sf = Singleflight()

    async def boom() -> str:
        raise ValueError("bad input")

    with pytest.raises(ValueError, match="bad input"):
        await sf.do("solo-key", boom)

    assert sf.in_flight_count == 0
