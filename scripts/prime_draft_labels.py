"""Pre-translate the public drafting labels for each (language, template) pair.

A draft in a non-English language needs its interface labels translated once by the live
LLM and cached on disk (`app/drafting/public_localization.py`). Until that cache is warm, the
first draft in a language/template pair depends on the LLM being reachable and under quota;
if it is not, the draft fails with "localization incomplete". Run this when the LLM quota is
healthy to remove that first-use dependency.

    python scripts/prime_draft_labels.py hindi marathi tamil
    python scripts/prime_draft_labels.py --all-supported --pause 3

Already-cached pairs are skipped quickly, so it is safe to re-run until nothing fails.
Failed templates are retried with a growing back-off (quota errors clear after a while).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database.mongodb import mongodb
from app.drafting.engine import LegalDraftEngine
from app.drafting.language_support import FULLY_SUPPORTED_LANGUAGES
from app.drafting.public_localization import prime_public_labels
from app.drafting.templates import list_templates


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("languages", nargs="*")
    parser.add_argument("--all-supported", action="store_true")
    parser.add_argument("--pause", type=float, default=2.0, help="seconds between templates")
    parser.add_argument("--rounds", type=int, default=3, help="retry rounds for failed templates")
    args = parser.parse_args()
    languages = sorted(
        FULLY_SUPPORTED_LANGUAGES - {"english", "hinglish"}
        if args.all_supported
        else set(args.languages)
    )
    if not languages:
        parser.error("name at least one language, or pass --all-supported")

    await mongodb.connect()
    llm = LegalDraftEngine().llm
    templates = list_templates()
    still_failing = 0
    for language in languages:
        pending = list(templates)
        for round_number in range(1, args.rounds + 1):
            failed = []
            for template in pending:
                started = time.perf_counter()
                if not await prime_public_labels(language, template, llm):
                    failed.append(template)
                if time.perf_counter() - started > 0.5:
                    await asyncio.sleep(args.pause)  # only throttle when an LLM call was made
            print(
                f"{language}: round {round_number} - {len(templates) - len(failed)} ok, {len(failed)} failed"
            )
            pending = failed
            if not pending:
                break
            await asyncio.sleep(20 * round_number)
        for template in pending:
            print(f"  STILL FAILING {language}/{template.draft_id}")
        still_failing += len(pending)
    await mongodb.close()
    return 1 if still_failing else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
