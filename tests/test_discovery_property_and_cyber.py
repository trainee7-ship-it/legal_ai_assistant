import asyncio

from app.drafting import discovery, recommendation
from app.drafting.conversation import DraftConversationEngine


def test_inherited_property_share_does_not_route_to_tenancy_possession() -> None:
    profile = discovery.default_matter_profile()
    for message in (
        "Mere pita ki death ke baad mere bhai ne poori property par kabza kar liya hai aur mera hissa dene se mana kar raha hai",
        "Property mein apna hissa maangne wala bhai",
        "Mujhe property mein apna kanooni hissa chahiye aur court se apne adhikaron ki raksha karni hai",
        "Abhi tak sirf baat hui hai.",
    ):
        discovery.apply_signals_to_profile(profile, message)

    result = recommendation.recommend(profile)

    assert result.candidates[0].draft_id == "property_partition_notice"
    assert all(
        candidate.draft_id != "tenancy_termination_notice" for candidate in result.candidates
    )


def test_cyber_fraud_safety_steps_continue_draft_intake() -> None:
    engine = DraftConversationEngine()
    memory = {
        "draft_mode": True,
        "draft_discovery_mode": True,
        "draft_stage": "describe_problem",
        "draft_language": "hinglish",
        "matter_profile": discovery.default_matter_profile(),
        "draft_discovery_questions_asked": [],
    }

    result = asyncio.run(
        engine._continue_discovery_describe(
            "test-session",
            "Kisi ne fake link bhejkar bank account se 25000 nikaal liye.",
            "hinglish",
            memory,
        )
    )

    assert result is not None
    assert "1930" in result.reply_text
    assert result.info.stage == "identify_role"
    assert memory["draft_urgent_guidance_shown"] is True
