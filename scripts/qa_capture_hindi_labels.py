"""Read-only discovery of public labels requiring translation; no model calls."""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.drafting.public_localization import prime_public_labels
from app.drafting.templates import get_template
from app.llm.base import LLMResponse
from scripts.qa_20_draft_edit_live import CASES


class Capture:
    def __init__(self):
        self.labels = {}

    async def chat(self, messages, **kwargs):
        content = messages[0].content
        self.labels.update(json.loads(content[content.index("\n{") + 1 :]))
        return LLMResponse(content="{}", provider="label-inspection", model="no-model")


async def main():
    provider = Capture()
    for template in CASES:
        await prime_public_labels("hindi", get_template(template), provider)
    target = Path("output/qa-20-draft-edits-20261012/hindi-labels-needed.json")
    target.write_text(json.dumps(provider.labels, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(provider.labels, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
