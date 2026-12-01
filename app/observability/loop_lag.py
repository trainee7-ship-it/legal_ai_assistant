"""Opt-in event-loop responsiveness monitor (``LOOP_LAG_MONITOR_ENABLED``).

A coroutine sleeps for a fixed interval and measures how late it wakes. Lateness
is time the loop could not schedule anything, e.g. CPU-heavy work holding the
GIL. It records only durations (no request data). Off by default; it costs
about ``1 / interval`` wake-ups per second when enabled.
"""

from __future__ import annotations

import asyncio
import time

import structlog

from app.observability.metrics import metrics

log = structlog.get_logger(__name__)


class LoopLagMonitor:
    def __init__(self, interval_s: float = 0.05, warn_ms: float = 250.0) -> None:
        self.interval_s = interval_s
        self.warn_ms = warn_ms
        self.max_lag_ms = 0.0
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    def take_max_lag_ms(self) -> float:
        """Return and reset the worst lag seen since the previous call."""
        value, self.max_lag_ms = self.max_lag_ms, 0.0
        return value

    async def _run(self) -> None:
        while True:
            expected = time.perf_counter() + self.interval_s
            await asyncio.sleep(self.interval_s)
            lag_ms = max(0.0, (time.perf_counter() - expected) * 1000)
            self.max_lag_ms = max(self.max_lag_ms, lag_ms)
            if lag_ms >= self.warn_ms:
                metrics.increment("event_loop_lag_over_threshold")
                log.warning("event_loop_lag", lag_ms=round(lag_ms, 1))


loop_lag_monitor = LoopLagMonitor()
