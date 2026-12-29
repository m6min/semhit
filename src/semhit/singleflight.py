"""Async singleflight to coalesce concurrent identical computations."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Hashable
from typing import Any, TypeVar

T = TypeVar("T")


class Singleflight:
    """Coalesce concurrent async calls sharing the same key into one execution."""

    def __init__(self) -> None:
        self._in_flight: dict[Hashable, asyncio.Future[Any]] = {}

    async def do(
        self,
        key: Hashable,
        fn: Callable[[], Awaitable[T]],
    ) -> tuple[T, bool]:
        """Run `fn` once per active key and share the result with concurrent callers.

        Returns:
            A `(result, coalesced)` tuple where `coalesced` is True if this caller
            waited on an existing in-flight execution, or False if it executed `fn`.
        """
        # already requested
        if key in self._in_flight:
            existing_future = self._in_flight[key]
            result = await existing_future
            return (result, True)

        loop = asyncio.get_running_loop()
        future: asyncio.Future[T] = loop.create_future()
        self._in_flight[key] = future
        try:
            result = await fn()
            if not future.done():
                future.set_result(result)
            return (result, False)
        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)
                future.exception()
            raise
        finally:
            # deadlock prevention
            self._in_flight.pop(key, None)

    @property
    def in_flight_count(self) -> int:
        """Return the number of currently active keys."""
        return len(self._in_flight)
