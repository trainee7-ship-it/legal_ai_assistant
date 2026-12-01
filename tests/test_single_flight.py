"""Part 28 Step 5 ("single-flight duplicate-request protection"): unit tests
for the generic coordinator (`app.services.single_flight.SingleFlightCoordinator`)
in isolation, independent of `ChatService`. `tests/test_chat_generation_single_
flight.py` covers the ChatService-level wiring (dedup key, isolation across
jurisdiction/KB-generation, integration with `/chat` and `/chat/stream`).
"""

import asyncio

import pytest

from app.services import single_flight as single_flight_module
from app.services.single_flight import SingleFlightCoordinator


def test_concurrent_identical_calls_run_the_factory_exactly_once() -> None:
    coordinator = SingleFlightCoordinator()
    call_count = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def factory() -> str:
        nonlocal call_count
        call_count += 1
        started.set()
        await release.wait()
        return "result"

    async def run() -> list[str]:
        leader_task = asyncio.ensure_future(coordinator.run("key-a", factory))
        await started.wait()
        follower_task = asyncio.ensure_future(coordinator.run("key-a", factory))
        # Give the follower a tick to actually join before releasing --
        # otherwise it might create its own leader if it ran first.
        await asyncio.sleep(0)
        release.set()
        return await asyncio.gather(leader_task, follower_task)

    results = asyncio.run(run())
    assert results == ["result", "result"]
    assert call_count == 1


def test_different_keys_run_independently() -> None:
    coordinator = SingleFlightCoordinator()
    calls: list[str] = []

    async def factory(key: str) -> str:
        calls.append(key)
        return key

    async def run() -> None:
        await asyncio.gather(
            coordinator.run("a", lambda: factory("a")),
            coordinator.run("b", lambda: factory("b")),
        )

    asyncio.run(run())
    assert sorted(calls) == ["a", "b"]


def test_entry_is_removed_after_successful_completion() -> None:
    coordinator = SingleFlightCoordinator()

    async def factory() -> str:
        return "done"

    asyncio.run(coordinator.run("key", factory))
    assert coordinator.in_flight_count() == 0


def test_a_failure_releases_the_in_flight_entry_so_the_next_call_retries() -> None:
    """ "Failures must release the in-flight entry" -- a leader that raises
    must not permanently wedge that key; the very next caller for the same
    key must get a fresh attempt, not an exception replayed forever from a
    stale registration."""
    coordinator = SingleFlightCoordinator()
    attempts = 0

    async def flaky_then_ok() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient failure")
        return "recovered"

    async def run() -> tuple[Exception | None, str]:
        first_error = None
        try:
            await coordinator.run("key", flaky_then_ok)
        except RuntimeError as exc:
            first_error = exc
        second_result = await coordinator.run("key", flaky_then_ok)
        return first_error, second_result

    error, result = asyncio.run(run())
    assert isinstance(error, RuntimeError)
    assert result == "recovered"
    assert attempts == 2
    assert coordinator.in_flight_count() == 0


def test_a_followers_own_cancellation_does_not_cancel_the_shared_leader() -> None:
    """ "Cancellation by one follower must not cancel the shared leader for
    everyone." A follower that times out (or is cancelled) waiting must
    leave the underlying generation running for the leader and any other
    follower still awaiting it."""
    coordinator = SingleFlightCoordinator()
    started = asyncio.Event()

    async def slow_factory() -> str:
        started.set()
        await asyncio.sleep(0.2)
        return "leader-result"

    async def run() -> tuple[str, str]:
        leader_task = asyncio.ensure_future(coordinator.run("key", slow_factory))
        await started.wait()
        # A follower with a tight timeout gives up before the leader finishes.
        with pytest.raises(TimeoutError):
            await coordinator.run("key", slow_factory, timeout=0.01)
        # The leader (and a fresh, patient follower) must still get the real result.
        leader_result = await leader_task
        another_follower_result = await coordinator.run("key", slow_factory)
        return leader_result, another_follower_result

    leader_result, late_join_result = asyncio.run(run())
    assert leader_result == "leader-result"
    # The key was already cleared by the time the second call ran (the first
    # leader had completed), so this is a fresh, independent call -- still
    # proves the coordinator recovered cleanly, not left in a broken state.
    assert late_join_result == "leader-result"


def test_capacity_guard_runs_uncoordinated_rather_than_blocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(single_flight_module, "_MAX_IN_FLIGHT", 0)
    coordinator = SingleFlightCoordinator()
    calls = 0

    async def factory() -> str:
        nonlocal calls
        calls += 1
        return "ok"

    async def run() -> list[str]:
        return list(
            await asyncio.gather(coordinator.run("key", factory), coordinator.run("key", factory))
        )

    results = asyncio.run(run())
    assert results == ["ok", "ok"]
    # Capacity guard means neither call was registered/deduped -- both ran
    # the factory independently rather than one blocking on the other.
    assert calls == 2
    assert coordinator.in_flight_count() == 0
