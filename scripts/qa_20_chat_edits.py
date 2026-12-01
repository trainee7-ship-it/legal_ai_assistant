"""Exercise natural-language edit routing with real handlers and an offline body provider.

The live-provider drafting matrix runs separately. This isolates command parsing,
conversation state and persistence from provider quotas; no production DB writes.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import settings
from app.drafting.conversation import DraftConversationEngine
from app.drafting.engine import LegalDraftEngine
from app.drafting.matrix_qa import OfflineDraftLLM
from app.drafting.templates import get_template
from scripts.qa_20_draft_edit_live import CASES, MemoryDrafts, MemoryVersions, fixture


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-file", default="chat-edit-results.json")
    args = parser.parse_args()
    settings.draft_legal_context_enabled = False
    rows = []
    output = Path("output/qa-20-draft-edits-20261012")
    for identifier in CASES:
        for language in ("english", "hindi"):
            template = get_template(identifier)
            fields = fixture(identifier, language)
            engine = LegalDraftEngine()
            engine.llm = OfflineDraftLLM()
            engine.drafts = MemoryDrafts()
            engine.versions = MemoryVersions()
            draft_id = "qa-chat-" + identifier + "-" + language
            await engine.drafts.insert(
                {
                    "_id": draft_id,
                    "draft_type": identifier,
                    "template_name": template.name,
                    "language": language,
                    "session_id": "qa-chat",
                    "user_id": None,
                    "fields": fields,
                    "sections": {"Facts of the Case": fields.get("facts", "")},
                    "lifecycle_state": "preview_ready",
                    "version": 1,
                }
            )
            conversation = DraftConversationEngine()
            conversation.draft_engine = engine
            conversation.extractor.llm = OfflineDraftLLM()
            memory = {
                "draft_mode": True,
                "draft_stage": "preview",
                "draft_template_id": identifier,
                "draft_id": draft_id,
                "draft_language": language,
                "draft_fields": fields,
            }
            key = "party_a_name" if "party_a_name" in fields else "applicant_name"
            second = next(
                (
                    field
                    for field in ("party_a_address", "applicant_address", "applicant_mobile")
                    if field in fields
                ),
                None,
            )
            changes = [(key, "विवेक मेहरा" if language == "hindi" else "Vivek Mehra")]
            if second:
                changes.append(
                    (
                        second,
                        "9000000202"
                        if "mobile" in second
                        else "56 नया मार्ग, लखनऊ - 226003"
                        if language == "hindi"
                        else "56 New Road, Lucknow - 226003",
                    )
                )
            for key, value in changes:
                field = template.get_field(key)
                label = field.hindi_label if language == "hindi" else field.label
                command = (
                    f"{label} {value} कर दो"
                    if language == "hindi"
                    else f"change {label} to {value}"
                )
                parsed = conversation.edit_interpreter.interpret(command, template, language)
                row = {
                    "template": identifier,
                    "language": language,
                    "command": command,
                    "expected_field": key,
                    "expected_value": value,
                    "parsed_action": parsed.action,
                    "parsed_field": parsed.target_field,
                    "parsed_value": parsed.new_value,
                    "issues": [],
                }
                if language == "hindi":
                    alternate = conversation.edit_interpreter.interpret(
                        f"बदलो {label}: {value}", template, language
                    )
                    row["alternate_command"] = f"बदलो {label}: {value}"
                    row["alternate_parsed_field"] = alternate.target_field
                    row["alternate_parsed_value"] = alternate.new_value
                if (
                    parsed.action != "replace_field"
                    or parsed.target_field != key
                    or parsed.new_value != value
                ):
                    row["issues"].append("command_parse_mismatch")
                try:
                    memory = {
                        "draft_mode": True,
                        "draft_stage": "preview",
                        "draft_template_id": identifier,
                        "draft_id": draft_id,
                        "draft_language": language,
                        "draft_fields": fields,
                    }
                    result = await conversation._continue_preview(
                        "qa-chat", command, language, memory
                    )
                    row["returned_stage"] = result.info.stage if result else None
                    row["returned_template"] = result.info.template_id if result else None
                    row["memory_template_after"] = memory.get("draft_template_id")
                    row["reply_excerpt"] = result.reply_text[:220] if result else ""
                    stored = await engine.drafts.find_by_id(draft_id)
                    if not result or result.info.stage != "preview":
                        row["issues"].append("not_returned_to_preview")
                    if stored["fields"].get(key) != value:
                        row["issues"].append("edit_not_persisted")
                    row["version"] = stored.get("version")
                except Exception as exc:  # noqa: BLE001 - record failures for each independent case
                    row["issues"].append("handler_error:" + type(exc).__name__)
                rows.append(row)
            print(f"CHECKED {identifier} {language}", flush=True)
    payload = {
        "scope": "Natural language -> edit handler -> regeneration -> in-memory persistence. Body LLM deliberately offline; not a live chat/browser test.",
        "commands": len(rows),
        "failed": sum(bool(row["issues"]) for row in rows),
        "results": rows,
    }
    (output / args.output_file).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"commands": len(rows), "failed": payload["failed"]}))


if __name__ == "__main__":
    asyncio.run(main())
