"""Process-local single-flight coordinator for deduplicating identical
concurrent LLM generation calls.

Scoped deliberately narrow, per KB_RETRIEVAL_FIX_REPORT_20260928.md's own
Part 28 Step 4/5 decision: wraps only the shared grounded-generation
operation beneath both `/chat` and `/chat/stream`
(`ChatService._generate_grounded_answer`'s call to
`_call_llm_with_grounding_retry`), not retrieval, caching, or the rest of
either request pipeline. Retrieval is cheap relative to an LLM round trip
and is not deduplicated here; the expensive, rate-limited resource this
exists to protect is Gemini call volume.

This app is deployed as a single Uvicorn worker process (`Dockerfile`'s
`CMD [... "uvicorn", "app.main:app" ...]` with no `--workers` flag, and
`docker-compose.production.yml`'s explicit `--workers 1`), so a plain
in-process `asyncio` structure is sufficient and correct for the actual
deployment. It does NOT coordinate across multiple worker processes or
machines -- a multi-worker deployment would need a distributed
leader-election (e.g. a Redis lock plus pub/sub to fan the leader's result
out to followers in other processes), which is out of scope here and is a
documented limitation, not something silently assumed away.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import structlog

log = structlog.get_logger(__name__)

T = TypeVar("T")

# Defensive ceiling only. Normal operation self-cleans via each task's own
# `add_done_callback` the instant it finishes -- bounded by the caller's
# existing per-call timeout / request deadline -- so under ordinary load this
# dict cannot grow without bound. This ceiling exists purely to stop a
# pathological bug in the caller's key function (e.g. one that accidentally
# produces a unique key per call) from retaining an unbounded number of task
# references; hitting it degrades to "run uncoordinated", never to blocking
# or evicting another caller's real in-flight leader.
_MAX_IN_FLIGHT = 512


class SingleFlightCoordinator:
    """Runs at most one in-flight coroutine per key at a time.

    The first caller for a given key (the "leader") starts `factory()` as a
    background task. Every other caller for the SAME key while it is still
    running (a "follower") awaits that same task instead of starting its
    own -- so N identical concurrent callers produce exactly one underlying
    call, not N. A follower's own cancellation (e.g. its HTTP client
    disconnected) never cancels the shared leader task other followers, or
    the leader itself, are still waiting on (`asyncio.shield`); the leader
    keeps running for whoever is still there to receive it, and this specific
    follower simply stops waiting and propagates its own cancellation as
    usual.
    """

    def __init__(self) -> None:
        self._in_flight: dict[str, asyncio.Task[Any]] = {}
        self._lock = asyncio.Lock()

    async def run(
        self, key: str, factory: Callable[[], Awaitable[T]], *, timeout: float | None = None
    ) -> T:
        """Runs (or joins) the generation identified by `key`.

        `timeout`, when given, bounds only THIS caller's wait for the result
        -- it never cancels the shared task itself, since other followers (or
        the leader) may still legitimately be waiting on it. A follower whose
        own, tighter request deadline expires first sees a plain
        `TimeoutError`, exactly as if its own uncoordinated call had timed
        out -- callers already handle that uniformly (`_call_llm_with_
        grounding_retry`'s own `call_with_hard_timeout` wrapping).
        """
        async with self._lock:
            task = self._in_flight.get(key)
            if task is None:
                if len(self._in_flight) >= _MAX_IN_FLIGHT:
                    log.warning("single_flight_capacity_exceeded", in_flight=len(self._in_flight))
                    task = None
                else:
                    task = asyncio.ensure_future(factory())
                    task.add_done_callback(lambda _: self._in_flight.pop(key, None))
                    self._in_flight[key] = task
        if task is None:
            # Capacity guard fired -- deliberately not registered, so this
            # caller runs its own independent call rather than blocking
            # indefinitely for a slot or evicting someone else's real leader.
            return await factory()
        if timeout is None:
            return await asyncio.shield(task)
        return await asyncio.wait_for(asyncio.shield(task), timeout=timeout)

    def in_flight_count(self) -> int:
        """Test/observability hook -- not used on any request path."""
        return len(self._in_flight)
