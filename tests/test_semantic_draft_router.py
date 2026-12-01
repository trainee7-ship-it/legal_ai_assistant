import asyncio

from app.drafting import discovery, recommendation
from app.drafting.workflow_policy import enrich_profile
from app.llm.base import LLMResponse


class _SemanticRouterLLM:
    async def chat(self, _messages, temperature=0.0):
        return LLMResponse(
            content=(
                '{"issues":[],"desired_reliefs":[],"user_role":[],"consent_status":[],'
                '"semantic_template_ids":[{"value":"property_partition_notice",'
                '"evidence":"my sibling refuses to recognise my inheritance entitlement"}]}'
            ),
            model="test",
            provider="test",
        )


def test_evidence_backed_semantic_candidate_routes_an_unusual_property_phrase() -> None:
    message = "After my father's death, my sibling refuses to recognise my inheritance entitlement."
    profile = discovery.default_matter_profile()
    profile["raw_description"] = message

    asyncio.run(enrich_profile(profile, message, "english", _SemanticRouterLLM()))

    assert profile["semantic_template_ids"] == ["property_partition_notice"]
    assert recommendation.recommend(profile).candidates[0].draft_id == "property_partition_notice"


def test_semantic_candidate_without_verbatim_evidence_is_rejected() -> None:
    class _UngroundedLLM(_SemanticRouterLLM):
        async def chat(self, _messages, temperature=0.0):
            return LLMResponse(
                content='{"semantic_template_ids":[{"value":"property_partition_notice","evidence":"invented"}]}',
                model="test",
                provider="test",
            )

    profile = discovery.default_matter_profile()
    asyncio.run(
        enrich_profile(profile, "I need help with my family matter.", "english", _UngroundedLLM())
    )

    assert profile["semantic_template_ids"] == []
