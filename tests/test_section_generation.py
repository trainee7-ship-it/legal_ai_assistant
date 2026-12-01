import asyncio
import time
from unittest.mock import AsyncMock

from app.drafting.engine import LegalDraftEngine
from app.drafting.section_generation import (
    plan_section_repairs,
    section_repair_prompt,
)
from app.drafting.templates import get_template
from app.schemas.drafting import DraftPreviewRequest


def test_plan_prioritizes_missing_and_short_substantive_sections() -> None:
    headings = (
        "Court",
        "Material Facts",
        "Legal Grounds",
        "Prayer",
        "Verification",
        "Signature Block",
    )
    sections = {
        "Court": "District Court",
        "Material Facts": "A short account.",
        "Legal Grounds": "",
        "Prayer": "The claimant seeks relief. " * 40,
        "Verification": "Verified.",
        "Signature Block": "Claimant",
    }

    plans = plan_section_repairs(headings, sections, 1200, max_repairs=2)

    assert [plan.heading for plan in plans] == ["Legal Grounds", "Material Facts"]
    assert all(plan.target_words >= 90 for plan in plans)


def test_plan_never_expands_fixed_execution_blocks() -> None:
    headings = ("Title", "Date", "Place", "Verification", "Signatures")
    assert plan_section_repairs(headings, {}, 2000) == ()


def test_repair_prompt_is_single_section_and_fact_locked() -> None:
    prompt = section_repair_prompt(
        heading="Legal Position",
        target_words=350,
        language="english",
        facts="Claim amount: 1800000",
        existing_section="Payment is overdue.",
        neighbouring_sections="## Facts\nInvoice dated 1 June.",
        verified_legal_context="None retrieved.",
        style_instruction="polite but firm",
    )

    assert prompt.rstrip().endswith("## Legal Position")
    assert "exactly one section" in prompt
    assert "1800000" in prompt
    assert "Do not invent facts" in prompt
    assert "polite but firm" in prompt


def test_section_repair_can_make_two_bounded_rounds() -> None:
    engine = LegalDraftEngine()
    template = get_template("legal_notice")
    assert template is not None
    first = " ".join(["first"] * 100)
    second = " ".join(["second"] * 300)
    engine._generate_once = AsyncMock(
        side_effect=[
            ({"Facts of the Case": first}, True, None),
            ({"Facts of the Case": second}, True, None),
        ]
    )

    repaired = asyncio.run(
        engine._repair_short_sections(
            template=template,
            request=DraftPreviewRequest(
                draft_id="legal_notice",
                fields={"facts": "A supplied event."},
            ),
            sections={"Facts of the Case": "short facts"},
            headings=("Facts of the Case",),
            verified_legal_context="None retrieved.",
            supplied_words=set(),
            generation_started=time.perf_counter(),
        )
    )

    assert engine._generate_once.await_count == 2
    assert repaired["Facts of the Case"] == second
