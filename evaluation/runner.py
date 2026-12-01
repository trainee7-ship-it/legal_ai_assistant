"""Executors that turn an `EvalCase` into an `Observation`, and the batch loop.

* `HttpExecutor`     - a running API (staging / local); multi-turn via session_id.
* `ReplayExecutor`   - re-scores recorded observations (offline, no network, no
                       LLM): this is how a code or checker change is compared
                       against the same captured behaviour.
* `CallableExecutor` - wraps any coroutine/function; used by unit tests and by
                       in-process runs with a scripted LLM.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol

import httpx

from evaluation.checks import CaseResult, evaluate
from evaluation.schema import EvalCase, Observation


class Executor(Protocol):
    async def run(self, case: EvalCase) -> Observation: ...


class HttpExecutor:
    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 90.0,
        headers: dict[str, str] | None = None,
        path: str = "/chat",
        rate_per_minute: float = 45.0,
        max_429_retries: int = 4,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """`rate_per_minute` paces requests below the API's per-IP limit (60/min
        by default) so the evaluation does not measure its own rate limiting;
        0 disables pacing. A 429 is retried after `Retry-After`."""
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.headers = headers or {}
        self.path = path
        self.rate_per_minute = rate_per_minute
        self.max_429_retries = max_429_retries
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._pace_lock = asyncio.Lock()
        self._next_slot = 0.0
        self.rate_limit_retries = 0

    async def _client_(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout, headers=self.headers, transport=self._transport
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    async def _wait_for_slot(self) -> None:
        if self.rate_per_minute <= 0:
            return
        interval = 60.0 / self.rate_per_minute
        async with self._pace_lock:
            now = time.monotonic()
            delay = self._next_slot - now
            if delay > 0:
                await asyncio.sleep(delay)
            self._next_slot = max(now, self._next_slot) + interval

    async def _post(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | None, float]:
        """(status, body, seconds spent in the successful request); pacing and
        429 back-off waits are NOT counted as latency."""
        client = await self._client_()
        for attempt in range(self.max_429_retries + 1):
            await self._wait_for_slot()
            started = time.perf_counter()
            response = await client.post(f"{self.base_url}{self.path}", json=payload)
            elapsed = time.perf_counter() - started
            if response.status_code == 429 and attempt < self.max_429_retries:
                self.rate_limit_retries += 1
                try:
                    wait = float(response.headers.get("Retry-After", ""))
                except ValueError:
                    wait = 20.0
                await asyncio.sleep(min(max(wait, 1.0), 70.0))
                continue
            break
        try:
            body = response.json()
        except ValueError:
            body = None
        return response.status_code, body if isinstance(body, dict) else None, elapsed

    async def run(self, case: EvalCase) -> Observation:
        session_id: str | None = None
        started = time.perf_counter()
        status, body = 0, None
        request_seconds = 0.0
        try:
            for turn in (*case.context, case.query):
                payload: dict[str, Any] = {"question": turn}
                if case.language and case.language != "auto":
                    payload["language"] = case.language
                if session_id:
                    payload["session_id"] = session_id
                status, body, elapsed = await self._post(payload)
                request_seconds += elapsed
                if body and body.get("session_id"):
                    session_id = body["session_id"]
                if status >= 400:
                    break
        except httpx.TimeoutException:
            return Observation(case.id, 0, None, time.perf_counter() - started, "timeout")
        except httpx.HTTPError as exc:
            return Observation(
                case.id, 0, None, time.perf_counter() - started, f"{type(exc).__name__}: {exc}"
            )
        return Observation(
            case.id,
            status,
            body,
            request_seconds,
            None,
            turns=len(case.context) + 1,
            extra={"wall_seconds": round(time.perf_counter() - started, 3)},
        )


class ReplayExecutor:
    def __init__(self, observations_path: str | Path) -> None:
        self._by_id: dict[str, Observation] = {}
        for line in Path(observations_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            self._by_id[row["case_id"]] = Observation(
                row["case_id"],
                row.get("http_status", 0),
                row.get("body"),
                row.get("latency_s", 0.0),
                row.get("error"),
                row.get("turns", 1),
            )

    async def run(self, case: EvalCase) -> Observation:
        if case.id not in self._by_id:
            return Observation(case.id, 0, None, 0.0, "not recorded in replay file")
        return self._by_id[case.id]


class CallableExecutor:
    def __init__(self, fn: Callable[[EvalCase], Awaitable[Observation] | Observation]) -> None:
        self._fn = fn

    async def run(self, case: EvalCase) -> Observation:
        result = self._fn(case)
        if asyncio.iscoroutine(result):
            result = await result
        return result  # type: ignore[return-value]


async def run_cases(
    cases: list[EvalCase],
    executor: Executor,
    *,
    concurrency: int = 2,
    on_result: Callable[[CaseResult, Observation], None] | None = None,
) -> tuple[list[CaseResult], list[Observation]]:
    """Run every case (bounded concurrency, input order preserved)."""
    semaphore = asyncio.Semaphore(max(1, concurrency))
    results: list[CaseResult | None] = [None] * len(cases)
    observations: list[Observation | None] = [None] * len(cases)

    async def one(index: int, case: EvalCase) -> None:
        async with semaphore:
            try:
                observation = await executor.run(case)
            except Exception as exc:  # noqa: BLE001 - one case must never abort the batch
                observation = Observation(case.id, 0, None, 0.0, f"{type(exc).__name__}: {exc}")
        result = evaluate(case, observation)
        results[index], observations[index] = result, observation
        if on_result:
            on_result(result, observation)

    await asyncio.gather(*(one(i, c) for i, c in enumerate(cases)))
    return [r for r in results if r], [o for o in observations if o]
