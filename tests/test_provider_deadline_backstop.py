import asyncio
import time

from app.llm.base import ChatMessage, LLMProvider
from app.llm.deadline import deadline
from app.llm.resilient import ResilientLLMProvider


class HangingProvider(LLMProvider):
    provider_name = "deadline-test"
    model = "test"

    async def chat(self, messages, temperature=0.1):
        await asyncio.Event().wait()

    async def stream(self, messages, temperature=0.1):
        yield ""

    async def health(self):
        return True


def test_wrapper_bounds_provider_that_ignores_transport_timeout():
    provider = ResilientLLMProvider(HangingProvider(), [], max_attempts=1)

    async def run():
        with deadline(5.1, label="test"):
            return await provider.chat([ChatMessage(role="user", content="test")])

    started = time.perf_counter()
    result = asyncio.run(run())
    assert time.perf_counter() - started < 7
    assert result.error
    assert result.error_kind == "timeout"
