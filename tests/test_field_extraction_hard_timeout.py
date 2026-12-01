"""Regression coverage for the ~986s field-collection hang found in a live
QA pass (`qa-100q-comprehensive-20260930/responses/T039_draft_field_collection.json`).

`DraftFieldExtractor._extract_with_llm` (`app/drafting/field_extraction.py`)
made a bare `await self.llm.chat(...)` with no hard-timeout wrapper, unlike
the sibling LLM call sites in `app/drafting/engine.py` and
`app/drafting/conversation.py` that already use `call_with_hard_timeout`
(see `tests/test_llm_deadline_hard_timeout.py`). A stalled-but-not-erroring
provider call left this one call site with no bound at all.
"""

import asyncio

from app.core.config import settings
from app.drafting.field_extraction import DraftFieldExtractor
from app.drafting.templates import get_template
from app.llm import deadline as deadline_module


async def _hang_forever(*_args, **_kwargs) -> str:
    await asyncio.Event().wait()
    return "never reached"


def _extractor_with_hanging_llm() -> DraftFieldExtractor:
    extractor = DraftFieldExtractor()
    extractor.llm.chat = _hang_forever
    return extractor


def test_a_stalled_llm_field_extraction_call_is_bounded_not_hung(monkeypatch) -> None:
    # Shrink the real budget `_extract_with_llm` passes to
    # `call_with_hard_timeout` (`settings.draft_generation_budget_seconds`,
    # 100s in production) so this test exercises the actual production
    # timeout path -- not a test-only substitute -- while staying fast.
    monkeypatch.setattr(settings, "draft_generation_budget_seconds", 0.05)
    monkeypatch.setattr(deadline_module, "HARD_TIMEOUT_GRACE_SECONDS", 0.05)
    template = get_template("cheque_bounce_notice")
    assert template is not None
    extractor = _extractor_with_hanging_llm()

    async def run() -> tuple[dict[str, str], float]:
        loop_start = asyncio.get_running_loop().time()
        # `extract()` must return promptly even though the LLM leg never
        # returns, because `_extract_with_llm`'s own `except Exception`
        # (which the `TimeoutError` `call_with_hard_timeout` raises
        # satisfies) degrades to "no extra fields" -- the same
        # graceful-degradation contract as any other provider failure.
        result = await extractor.extract("dishonour_date is 10-08-2026", template)
        return result, asyncio.get_running_loop().time() - loop_start

    # The rule-based pass still finds `dishonour_date` even though the LLM
    # leg never returns -- this proves the stall degrades gracefully
    # (pre-existing contract for a failed LLM-assisted pass) rather than
    # raising out of `extract()` or hanging it. Bounded well under what
    # "hang forever" (or the live ~986s QA repro) would otherwise mean.
    extracted, elapsed = asyncio.run(asyncio.wait_for(run(), timeout=5.0))
    assert extracted.get("dishonour_date") == "10-08-2026"
    assert elapsed < 2.0


def test_a_healthy_llm_field_extraction_call_is_unaffected() -> None:
    from unittest.mock import AsyncMock

    from app.llm.base import LLMResponse

    template = get_template("cheque_bounce_notice")
    assert template is not None
    extractor = DraftFieldExtractor()
    extractor.llm.chat = AsyncMock(
        return_value=LLMResponse(content="{}", model="test", provider="test")
    )
    extracted = asyncio.run(extractor.extract("dishonour_date is 10-08-2026", template))
    assert extracted.get("dishonour_date") == "10-08-2026"
