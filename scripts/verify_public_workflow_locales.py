"""Integration check: translate public catalogue vocabulary, never user facts."""
import asyncio
import json
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
from app.core.windows_runtime import repair_windows_host_env

repair_windows_host_env()
from app.core.logger import configure_logging
from app.drafting.field_label_translations import localized_field_label
from app.drafting.public_localization import prime_public_labels
from app.drafting.templates import get_template
from app.llm.factory import LLMFactory

configure_logging()


async def main():
    template = get_template("child_custody_petition")
    provider = LLMFactory.create_resilient(timeout_seconds=60)
    results = []
    for language in ("tamil", "assamese", "urdu"):
        ready = await prime_public_labels(language, template, provider)
        row = {"language": language, "public_vocabulary_ready": ready,
               "all_field_labels_localized": ready and all(localized_field_label(template.draft_id, field, language) != field.label for field in template.all_fields())}
        results.append(row)
        print(json.dumps(row), flush=True)
    (repo.parent / "temp" / "workflow-live-locales.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


asyncio.run(main())
