"""Live end-to-end BNSS section regression (read-only: only POSTs /chat).

For each section asks "BNSS section N" in a fresh session and records whether the
answer is grounded in a BNSS source that carries that section, which source
document supplied it, latency, cache state and the server's stage timings.
Correctness is judged against the SOURCE PDF text of the canonical Gazette: the
answer must overlap the provision's own first 200 characters.

Usage:
    python scripts/qa_bnss_final14_regression.py --out .tmp/bnss_regression_before.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
import uuid

import httpx
import pymupdf

BASE_URL = "http://127.0.0.1:8010"
PDF_PATH = "storage/knowledge_base/BNSS_2023_Official_Gazette.pdf"
CANONICAL = "BNSS_2023_Official_Gazette.pdf"
COMMENCEMENT_NOTIFICATION = "BNSS_Commencement_Notification_SO_848E_23Feb2024.pdf"
SECTIONS = sorted(
    {
        # the user's list
        35, 79, 127, 147, 173, 185, 187, 198, 237, 262, 284, 291, 295, 355, 360, 418, 435,
        462, 463, 482, 492, 526, 527,
        # the rest of the final 14 and the earlier 9
        90, 238,
    }
)  # fmt: skip
_FOOTNOTE = re.compile(r"^\s*(?:Ins|Subs|Omitted|Rep|Added|The\s+words|The\s+figures|Clause)\b")


def pdf_bodies() -> dict[int, str]:
    found: dict[int, str] = {}
    pattern = re.compile(r"(?m)^[ \t]*(\d{1,3})\.[ \t]+(?=(.{0,260}))", re.DOTALL)
    for page in pymupdf.open(PDF_PATH):
        for match in pattern.finditer(page.get_text()):
            number, rest = int(match.group(1)), match.group(2)
            if number not in found and not _FOOTNOTE.match(rest):
                found[number] = rest
    return found


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", text.lower())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--canonical-only",
        action="store_true",
        help="filter retrieval to the canonical Gazette (the response cache key ignores "
        "metadata_filters: bump kb-generation before and after)",
    )
    parser.add_argument(
        "--official-only",
        action="store_true",
        help="filter retrieval to the Gazette plus the commencement notification, i.e. "
        "everything except the consolidated duplicate",
    )
    args = parser.parse_args()
    bodies = pdf_bodies()
    rows = []
    with httpx.Client(timeout=120.0) as client:
        for number in SECTIONS:
            payload = {"question": f"BNSS section {number}", "session_id": str(uuid.uuid4())}
            if args.canonical_only:
                payload["metadata_filters"] = {"source_document": CANONICAL}
            elif args.official_only:
                payload["metadata_filters"] = {
                    "source_document": [CANONICAL, COMMENCEMENT_NOTIFICATION]
                }
            started = time.perf_counter()
            response = client.post(f"{BASE_URL}/chat", json=payload)
            total_ms = round((time.perf_counter() - started) * 1000)
            body = response.json() if response.status_code == 200 else {}
            sources = body.get("sources", [])
            matching = [s for s in sources if str(s.get("section") or "").upper() == str(number)]
            target = words(bodies.get(number, ""))
            overlap = len(target & words(body.get("answer", ""))) / len(target) if target else 0.0
            rows.append(
                {
                    "section": number,
                    "http": response.status_code,
                    "refused": bool(body.get("no_verified_context")),
                    "section_source_documents": sorted({s["source_document"] for s in matching}),
                    "canonical_source": any(s["source_document"] == CANONICAL for s in matching),
                    "section_verified": any(
                        s.get("verification_status") == "verified" for s in matching
                    ),
                    "pdf_overlap": round(overlap, 2),
                    "answer_correct": bool(matching) and overlap >= 0.3,
                    "cache_hit": body.get("cache_hit"),
                    "source_count": len(sources),
                    "total_request_ms": total_ms,
                    "stage_timings_ms": body.get("stage_timings_ms", {}),
                }
            )
            row = rows[-1]
            print(
                number,
                "OK " if row["answer_correct"] else "BAD",
                row["section_source_documents"],
                f"overlap={row['pdf_overlap']}",
                f"{total_ms}ms",
                row["cache_hit"],
            )
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
    print("correct", sum(r["answer_correct"] for r in rows), "of", len(rows))


if __name__ == "__main__":
    main()
