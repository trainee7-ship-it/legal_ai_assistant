"""The resilient LLM wrapper must expose failover/failure counters (alerts depend on them)."""

import asyncio

from app.llm.base import ChatMessage, LLMProvider, LLMResponse
from app.llm.resilient import ResilientLLMProvider
from app.observability.metrics import metrics


class _Stub(LLMProvider):
    def __init__(self, name: str, ok: bool) -> None:
        self.provider_name = name
        self.model = "m"
        self.ok = ok

    async def chat(self, messages: list[ChatMessage], temperature: float = 0.1) -> LLMResponse:
        if self.ok:
            return LLMResponse(content="answer", model="m", provider=self.provider_name)
        return LLMResponse(
            content="",
            model="m",
            provider=self.provider_name,
            error="down",
            error_kind="provider_error",
        )

    async def stream(self, *args: object, **kwargs: object):  # type: ignore[override]
        yield ""

    async def health(self) -> bool:
        return self.ok


def _delta(name: str, before: dict[str, int]) -> int:
    return metrics.counters.get(name, 0) - before.get(name, 0)


def test_failover_and_total_failure_are_counted() -> None:
    before = dict(metrics.counters)
    provider = ResilientLLMProvider(
        _Stub("a", False), [_Stub("b", True)], max_attempts=1, initial_backoff_seconds=0
    )
    response = asyncio.run(provider.chat([ChatMessage(role="user", content="hi")]))
    assert response.content == "answer"
    assert _delta("llm.provider_errors", before) == 1
    assert _delta("llm.provider_failed_over", before) == 1
    assert _delta("llm.calls_succeeded", before) == 1
    assert _delta("llm.all_providers_failed", before) == 0

    before = dict(metrics.counters)
    dead = ResilientLLMProvider(
        _Stub("a", False), [_Stub("b", False)], max_attempts=1, initial_backoff_seconds=0
    )
    assert asyncio.run(dead.chat([ChatMessage(role="user", content="hi")])).error
    assert _delta("llm.all_providers_failed", before) == 1
