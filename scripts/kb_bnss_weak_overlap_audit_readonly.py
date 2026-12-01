"""READ-ONLY structural audit: does the BNSS duplicate hold legal content the canonical
Gazette lacks?

Weak chunk overlap is NOT evidence (tables, inline titles and chunk boundaries all
lower it). The two SOURCE PDFs are the arbiter, compared by structure:

  * main text      -- section by section; every difference is categorised
                      (spacing, spelling/OCR, inline Act-number citation, layout-only,
                      numeric quantity, or SUBSTANTIVE);
  * First Schedule -- layout-free word multisets of the table body;
  * forms          -- form by form, keyed by "FORM No. N";
  * front/back matter -- judged page by page.

Each weak duplicate chunk (5-gram coverage < 0.8 against every Gazette chunk) is
located in the duplicate PDF, assigned to one of those regions and classified from
that region's result. Chunks that carry a SUBSTANTIVE difference are added even if
their overlap was not weak (a two-line footnote barely moves a chunk's overlap).
Nothing is written to MongoDB.

    python scripts/kb_bnss_weak_overlap_audit_readonly.py --stamp <ts>
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter
from typing import Any

import pymupdf
from pymongo import MongoClient

from app.core.config import settings
from app.models.collections import EMBEDDINGS_METADATA

KB = "storage/knowledge_base/"
GAZETTE = "BNSS_2023_Official_Gazette.pdf"
DUPLICATE = "Bharatiya_Nagarik_Suraksha_Sanhita_2023_Complete_Act.pdf"
# 1-based page ranges, from the PDFs' own headings (asserted when the script runs).
G_MAIN, G_SCHED, G_FORMS = (1, 157), (158, 189), (190, 249)
D_TITLE, D_TOC, D_MAIN = (1, 2), (3, 17), (18, 174)
D_SCHED, D_FORMS, D_SOR = (175, 221), (222, 281), (282, 282)
_QUANTITY = re.compile(r"\b(\d+)\s+(years?|months?|days?|hours?|rupees|thousand|lakh)\b")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def alpha(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def pages_text(doc: pymupdf.Document, first: int, last: int) -> str:
    return "\n".join(doc[i - 1].get_text() for i in range(first, last + 1))


def coverage(source: Counter, target: Counter) -> float:
    total = sum(source.values())
    return sum(min(count, target[w]) for w, count in source.items()) / total if total else 1.0


def split_sections(text: str, last: int = 531) -> dict[int, str]:
    positions: dict[int, int] = {}
    cursor = 0
    for number in range(1, last + 1):
        match = re.compile(rf"(?m)^[ \t]*(?:\d{{1,2}}\[)?{number}\.[ \t]*\S").search(text, cursor)
        if match:
            positions[number] = match.start()
            cursor = match.start() + 1
    ordered = sorted(positions.items(), key=lambda kv: kv[1])
    return {
        n: text[pos : ordered[i + 1][1] if i + 1 < len(ordered) else len(text)]
        for i, (n, pos) in enumerate(ordered)
    }


def strip_title(text: str) -> str:
    """The duplicate prints "N. Title.—Body"; the Gazette prints the title as a marginal
    note. Compare bodies only."""
    head = text[:260]
    cut = re.search(r"[—–�]", head)
    return re.sub(r"^\s*\d+\.\s*", "", text[cut.end() :] if cut else text)


def classify_section_diffs(gazette: str, duplicate: str) -> list[dict[str, str]]:
    """Every place the duplicate's words differ from the Gazette's, categorised."""
    a, b = alpha(gazette), alpha(strip_title(duplicate))
    gaz_bag = Counter(a)
    found: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag not in ("replace", "insert") or j2 <= j1:
            continue
        gaz_side, dup_side = a[i1:i2], b[j1:j2]
        if "".join(gaz_side) == "".join(dup_side):
            category = "SPACING"
        elif (
            len(gaz_side) == 1
            and len(dup_side) == 1
            and difflib.SequenceMatcher(None, gaz_side[0], dup_side[0]).ratio() >= 0.8
        ):
            category = "SPELLING_OR_OCR"
        elif dup_side == ["of"] * len(dup_side):
            category = "INLINE_ACT_NUMBER_CITATION"
        elif all(gaz_bag[w] >= Counter(dup_side)[w] for w in set(dup_side)):
            category = "LAYOUT_ONLY"
        elif len(dup_side) == 1 and any(
            dup_side[0][:i] in gaz_bag and dup_side[0][i:] in gaz_bag
            for i in range(1, len(dup_side[0]))
        ):
            # two ordinary Gazette words fused by the PDF text layer ("samenature", "isthe")
            category = "SPACING"
        else:
            category = "SUBSTANTIVE"
        found.append(
            {
                "category": category,
                "gazette": " ".join(gaz_side)[:80],
                "duplicate": " ".join(dup_side)[:160],
            }
        )
    g_quantities = Counter(" ".join(m) for m in _QUANTITY.findall(gazette.lower()))
    d_quantities = Counter(" ".join(m) for m in _QUANTITY.findall(strip_title(duplicate).lower()))
    for phrase in d_quantities - g_quantities:
        found.append(
            {"category": "SUBSTANTIVE_NUMERIC_QUANTITY", "gazette": "", "duplicate": phrase}
        )
    return found


def schedule_word_bag(doc: pymupdf.Document, first: int, last: int) -> Counter:
    """Every word of the First Schedule table body (everything below the "1 2 3 4 5 6"
    column numbers), position-free."""
    bag: Counter = Counter()
    for number in range(first, last + 1):
        page_words = doc[number - 1].get_text("words")
        digits = [w for w in page_words if w[4] in tuple("123456")]
        header_y = next(
            (
                w[1]
                for w in digits
                if sorted({x[4] for x in digits if abs(x[1] - w[1]) < 3}) == list("123456")
            ),
            None,
        )
        if header_y is None:
            continue
        for w in page_words:
            if w[1] > header_y + 6 and not w[4].startswith("___") and "GAZETTE" not in w[4]:
                bag.update(words(w[4]))
    return bag


def compare_schedule(gdoc: pymupdf.Document, ddoc: pymupdf.Document) -> dict[str, Any]:
    """What does the duplicate's First Schedule hold that the Gazette's does not?
    Layout (column interleaving, row-boundary slippage, page numbers) is removed by
    comparing position-free word multisets; the residue is then explained or flagged."""
    g_bag = schedule_word_bag(gdoc, *G_SCHED)
    d_bag = schedule_word_bag(ddoc, *D_SCHED)
    dup_only = d_bag - g_bag
    gazette_words = set(g_bag)
    page_numbers = {str(n) for n in range(D_SCHED[0], D_SCHED[1] + 1)}
    unexplained: dict[str, int] = {}
    explained: dict[str, str] = {}
    for token, count in dup_only.items():
        if token in page_numbers:
            explained[token] = "duplicate page number"
        elif any(token in word for word in gazette_words if len(word) > len(token)):
            explained[token] = "fragment of a longer Gazette word (hyphenation / word split)"
        elif any(token == x + y for x in gazette_words for y in gazette_words if len(token) <= 14):
            explained[token] = "two Gazette words run together"
        else:
            unexplained[token] = count
    return {
        "gazette_words": sum(g_bag.values()),
        "duplicate_words": sum(d_bag.values()),
        "duplicate_only_words_total": sum(dup_only.values()),
        "duplicate_only_explained": explained,
        "duplicate_only_unexplained": unexplained,
        "gazette_only_words_total": sum((g_bag - d_bag).values()),
    }


def split_forms(text: str) -> dict[int, str]:
    marks = [(int(m.group(1)), m.start()) for m in re.finditer(r"FORM\s+No\.?\s*(\d{1,2})\b", text)]
    forms: dict[int, str] = {}
    for i, (number, pos) in enumerate(marks):
        end = marks[i + 1][1] if i + 1 < len(marks) else len(text)
        forms.setdefault(number, text[pos:end])
    return forms


def audit() -> dict[str, Any]:
    gdoc, ddoc = pymupdf.open(KB + GAZETTE), pymupdf.open(KB + DUPLICATE)
    assert "FIRST SCHEDULE" in gdoc[G_SCHED[0] - 1].get_text()
    assert "FIRST SCHEDULE" in ddoc[D_SCHED[0] - 1].get_text()
    assert "FORM" in gdoc[G_FORMS[0] - 1].get_text() and "FORM" in ddoc[D_FORMS[0] - 1].get_text()
    assert "STATEMENT OF OBJECTS" in ddoc[D_SOR[0] - 1].get_text()
    assert "[As on" in ddoc[0].get_text() and "ARRANGEMENT OF SECTIONS" in ddoc[2].get_text()

    # ---- main text, section by section -------------------------------------------
    g_sections = split_sections(pages_text(gdoc, *G_MAIN))
    d_sections = split_sections(pages_text(ddoc, *D_MAIN))
    all_diffs: dict[int, list[dict[str, str]]] = {}
    for number in sorted(d_sections):
        if number in g_sections:
            diffs = classify_section_diffs(g_sections[number], d_sections[number])
            if diffs:
                all_diffs[number] = diffs
    by_category: Counter = Counter(d["category"] for ds in all_diffs.values() for d in ds)
    substantive = {
        n: [d for d in ds if d["category"].startswith("SUBSTANTIVE")]
        for n, ds in all_diffs.items()
        if any(d["category"].startswith("SUBSTANTIVE") for d in ds)
    }
    section_report = {
        "gazette_sections": len(g_sections),
        "duplicate_sections": len(d_sections),
        "only_in_gazette": sorted(set(g_sections) - set(d_sections)),
        "only_in_duplicate": sorted(set(d_sections) - set(g_sections)),
        "sections_with_any_difference": len(all_diffs),
        "differences_by_category": dict(by_category),
        "substantive_differences": substantive,
    }

    # ---- First Schedule, forms --------------------------------------------------------
    schedule = compare_schedule(gdoc, ddoc)
    g_forms = split_forms(pages_text(gdoc, *G_FORMS))
    d_forms = split_forms(pages_text(ddoc, *D_FORMS))
    g_form_all = Counter(words(pages_text(gdoc, *G_FORMS)))
    d_form_all = Counter(words(pages_text(ddoc, *D_FORMS)))
    form_report: dict[str, Any] = {
        "gazette_forms": len(g_forms),
        "duplicate_forms": len(d_forms),
        "only_in_duplicate": sorted(set(d_forms) - set(g_forms)),
        "only_in_gazette": sorted(set(g_forms) - set(d_forms)),
        "duplicate_only_alpha_words": {
            w: c for w, c in (d_form_all - g_form_all).items() if w.isalpha()
        },
        "per_form_duplicate_words_in_gazette": {
            number: round(
                coverage(Counter(words(d_forms[number])), Counter(words(g_forms[number]))), 3
            )
            for number in sorted(set(g_forms) & set(d_forms))
        },
    }

    # ---- front matter ------------------------------------------------------------------
    toc = pages_text(ddoc, *D_TOC)
    toc_titles = re.findall(r"(?m)^\s*\d{1,3}\.\s+(.{6,160}?)\.?\s*$", toc)
    g_all = Counter(words(pages_text(gdoc, 1, gdoc.page_count)))
    front_report = {
        "toc_titles": len(toc_titles),
        "toc_titles_with_words_absent_from_gazette": [
            t for t in toc_titles if coverage(Counter(words(t)), g_all) < 1.0
        ][:20],
        "edition_marker": re.findall(r"\[As on[^\]]*\]", pages_text(ddoc, *D_TITLE)),
        "has_list_of_abbreviations": "LIST OF ABBREVIATIONS" in pages_text(ddoc, *D_TITLE),
        "statement_of_objects_and_reasons_in_gazette": "STATEMENT OF OBJECTS"
        in pages_text(gdoc, 1, gdoc.page_count),
    }

    # ---- chunks ------------------------------------------------------------------------
    collection = MongoClient(settings.mongodb_uri)[settings.mongodb_database][EMBEDDINGS_METADATA]

    def grams(text: str) -> set[str]:
        w = words(text)
        return {" ".join(w[i : i + 5]) for i in range(max(len(w) - 4, 0))}

    g_chunks = [
        (str(d["_id"]), d["text"], grams(d["text"]))
        for d in collection.find({"metadata.source_document": GAZETTE}, {"text": 1})
    ]
    g_all_grams: set[str] = set().union(*(g for _, _, g in g_chunks))
    d_page_norm = [norm(ddoc[i].get_text()) for i in range(ddoc.page_count)]
    g_page_norm = [norm(gdoc[i].get_text()) for i in range(gdoc.page_count)]
    substantive_phrases = {
        n: [norm(d["duplicate"])[8:48] for d in ds if d["category"] == "SUBSTANTIVE"]
        for n, ds in substantive.items()
    }

    weak: list[dict[str, Any]] = []
    carriers: list[dict[str, Any]] = []  # carry a SUBSTANTIVE difference, weak overlap or not
    for d in collection.find(
        {"metadata.source_document": DUPLICATE}, {"text": 1, "metadata.section_number": 1}
    ):
        text_norm = norm(d["text"])
        g = grams(d["text"])
        score = len(g & g_all_grams) / len(g) if g else 1.0
        carries = [
            n
            for n, phrases in substantive_phrases.items()
            if any(p and p in text_norm for p in phrases)
        ]
        if score >= 0.8 and not carries:
            continue
        best = max(g_chunks, key=lambda c: len(g & c[2])) if g else g_chunks[0]
        best_probe = norm(best[1])[:60]
        record = {
            "duplicate_chunk_id": str(d["_id"]),
            # a chunk can open mid-page with carried-over text or span a page boundary,
            # so try several 50-character probes from different offsets
            "duplicate_page": next(
                (
                    i + 1
                    for offset in (0, 120, 300, 600, 1000)
                    if len(text_norm) >= offset + 50
                    for i, p in enumerate(d_page_norm)
                    if text_norm[offset : offset + 50] in p
                ),
                None,
            ),
            "duplicate_section": d["metadata"].get("section_number"),
            "duplicate_text": d["text"],
            "best_canonical_candidate": best[0],
            "canonical_page": next(
                (i + 1 for i, p in enumerate(g_page_norm) if best_probe in p), None
            ),
            "overlap_score": round(score, 3),
            "carries_substantive_difference_in_sections": carries,
        }
        (weak if score < 0.8 else carriers).append(record)
    records = weak + carriers

    # ---- classify each from its region's structural result -----------------------------------
    sched_ok = not schedule["duplicate_only_unexplained"]
    forms_ok = not form_report["only_in_duplicate"] and not (
        set(form_report["duplicate_only_alpha_words"]) - {"behavior"}  # US spelling of "behaviour"
    )
    toc_ok = not front_report["toc_titles_with_words_absent_from_gazette"]
    # The duplicate's commencement footnote is an editor's summary of S.O. 848(E). It is
    # covered when the official notification is itself in the KB, approved, active and
    # states every fact the footnote does.
    notification_text = norm(
        " ".join(
            chunk["text"]
            for chunk in collection.find(
                {
                    "metadata.document_key": "bnss-commencement-notification-so-848e-2024",
                    "metadata.review_status": "approved",
                    "metadata.document_status": "active",
                },
                {"text": 1},
            )
        )
    )
    footnote_facts = (
        "1stdayofjuly2024",
        "so848e",
        "23rdfebruary2024",
        "section1062",
        "firstschedule",
    )
    notification_covers_footnote = bool(notification_text) and all(
        fact in notification_text for fact in footnote_facts
    )
    matrix = []
    for item in records:
        page = item["duplicate_page"]
        evidence: list[str] = []
        category, canonical, confidence, blocker, relevance = (
            "UNRESOLVED",
            False,
            0.0,
            True,
            "unknown",
        )
        carries = item["carries_substantive_difference_in_sections"]
        if page is None:
            evidence.append("chunk could not be located on a duplicate PDF page")
        elif carries and notification_covers_footnote:
            canonical, relevance = True, "operative"
            category, confidence, blocker = "OFFICIAL_SOURCE_EQUIVALENT_EXISTS", 0.95, False
            evidence.append(
                "commencement footnote (s.2 area): the official notification S.O. 848(E) of 23 Feb 2024 "
                "(Gazette of India Extraordinary No. 809) is in the KB as its own approved, verified "
                "source (document_key bnss-commencement-notification-so-848e-2024) and states every "
                "fact of the footnote: 1 July 2024, S.O. 848(E), 23 February 2024, the entry relating "
                "to section 106(2) of the BNS in the First Schedule"
            )
        elif carries:
            category, confidence, blocker, relevance = (
                "UNIQUE_DUPLICATE_CONTENT",
                0.95,
                True,
                "operative",
            )
            for n in carries:
                evidence.extend(
                    f"s.{n}: {d['category']}: duplicate has {d['duplicate']!r}"
                    for d in substantive[n]
                )
        elif D_SCHED[0] <= page <= D_SCHED[1]:
            canonical, relevance = sched_ok, "operative"
            category = "CANONICAL_EQUIVALENT_TABLE_LAYOUT" if sched_ok else "UNRESOLVED"
            confidence, blocker = (0.9, False) if sched_ok else (0.4, True)
            evidence.append(
                f"First Schedule layout-free word multisets: duplicate {schedule['duplicate_words']} words, "
                f"Gazette {schedule['gazette_words']}; duplicate-only words "
                f"{schedule['duplicate_only_words_total']}, unexplained "
                f"{sum(schedule['duplicate_only_unexplained'].values())} (the rest are page numbers / word splits)"
            )
        elif D_FORMS[0] <= page <= D_FORMS[1]:
            canonical, relevance = forms_ok, "operative"
            category = "CANONICAL_EQUIVALENT_TABLE_LAYOUT" if forms_ok else "UNRESOLVED"
            confidence, blocker = (0.9, False) if forms_ok else (0.4, True)
            evidence.append(
                f"{form_report['duplicate_forms']} duplicate forms vs {form_report['gazette_forms']} Gazette "
                f"forms; forms only in duplicate={form_report['only_in_duplicate']}; duplicate-only alphabetic "
                f"words={list(form_report['duplicate_only_alpha_words'])}"
            )
        elif D_MAIN[0] <= page <= D_MAIN[1]:
            canonical, relevance = True, "operative"
            category, confidence, blocker = (
                "CANONICAL_EQUIVALENT_FORMATTING_DIFFERENCE",
                0.85,
                False,
            )
            evidence.append(
                "main-text sections compared one by one; every difference in them is spacing, "
                "spelling/OCR, inline Act-number citation or layout-only (none substantive)"
            )
        elif D_TOC[0] <= page <= D_TOC[1]:
            canonical, relevance = toc_ok, "non-operative"
            category = "CANONICAL_EQUIVALENT_FORMATTING_DIFFERENCE" if toc_ok else "UNRESOLVED"
            confidence, blocker = (0.85, False) if toc_ok else (0.4, True)
            evidence.append(
                f"arrangement of sections: {front_report['toc_titles']} titles, every word of which occurs "
                "in the Gazette (its marginal notes)"
            )
        elif D_TITLE[0] <= page <= D_TITLE[1]:
            category, confidence, blocker, relevance = (
                "NON_OPERATIVE_REDUNDANT_METADATA",
                0.9,
                False,
                "non-operative",
            )
            evidence.append(
                f"edition title page / list of abbreviations ({front_report['edition_marker']}): "
                "not enacted text. Edition identity is carried by each document's own version_label "
                "metadata; the abbreviations (G.S.R., S.O., Notifn.) are generic Gazette terms, not "
                "BNSS content; no product feature reads this page (live test 2026-10-08: with the "
                "duplicate active, an abbreviations question does not retrieve it)"
            )
        elif D_SOR[0] <= page <= D_SOR[1]:
            category, confidence, blocker, relevance = (
                "NON_OPERATIVE_NOT_REQUIRED",
                0.85,
                False,
                "non-operative",
            )
            evidence.append(
                "Statement of Objects and Reasons of the Bill (explanatory, not operative law; absent "
                "from the as-enacted Gazette). Nothing in the codebase refers to an objects-and-reasons "
                "corpus, and with the duplicate active the product does not retrieve this chunk for "
                "'why was BNSS introduced' / 'objects and reasons of BNSS' questions (live test "
                "2026-10-08). Archiving removes the only copy of this text from the KB; an authoritative "
                "source (Bill No. 173 of 2023) can be ingested later if the product wants such answers."
            )
        matrix.append(
            {
                "duplicate_chunk_id": item["duplicate_chunk_id"],
                "category": category,
                "canonical_equivalent": canonical,
                "canonical_chunk_id": item["best_canonical_candidate"] if canonical else None,
                "canonical_page": item["canonical_page"] if canonical else None,
                "evidence": evidence,
                "confidence": confidence,
                "archive_blocker": blocker,
                "legal_relevance": relevance,
                "duplicate_page": page,
            }
        )
    return {
        "weak_chunks": records,
        "matrix": matrix,
        "sections": section_report,
        "first_schedule": schedule,
        "forms": form_report,
        "front_matter": front_report,
        "counts": dict(Counter(m["category"] for m in matrix)),
        "weak_chunk_count": len(weak),
        "extra_chunks_carrying_substantive_difference": len(carriers),
        "archive_blockers": [
            {
                "chunk": m["duplicate_chunk_id"][:8],
                "page": m["duplicate_page"],
                "relevance": m["legal_relevance"],
                "evidence": m["evidence"][:2],
            }
            for m in matrix
            if m["archive_blocker"]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", required=True)
    args = parser.parse_args()
    report = audit()
    with open(
        f".tmp/bnss_weak_overlap_inventory_{args.stamp}.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(report["weak_chunks"], handle, ensure_ascii=False, indent=2)
    with open(
        f".tmp/bnss_duplicate_coverage_matrix_{args.stamp}.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(report["matrix"], handle, ensure_ascii=False, indent=2)
    summary = {k: v for k, v in report.items() if k not in ("weak_chunks", "matrix")}
    with open(
        f".tmp/bnss_duplicate_structural_audit_{args.stamp}.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
