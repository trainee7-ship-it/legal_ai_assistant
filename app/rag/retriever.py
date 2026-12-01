import asyncio
import difflib
import re
import time
from typing import Any

import structlog

from app.cache.semantic_cache import retrieval_cache
from app.cache.statute_context import extract_statute_identity, foreign_statute_chunk
from app.core.config import settings
from app.intent.detector import (
    ACT_FULL_NAME_TO_ABBREVIATION,
    parse_section_lookup,
    parse_section_lookup_act,
)
from app.observability.metrics import Timer, metrics
from app.rag import retrieval_timing
from app.rag.coverage_gaps import matches_total_absence_topic
from app.rag.embeddings import EmbeddingProvider
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.kb_jurisdiction import filter_by_matter_context, shared_retrieval_filters
from app.rag.query_rewriter import (
    CONCEPT_SECTION_RULES,
    CONSTITUTION_TOPIC_ARTICLES,
    FIR_BNSS_SECTION_NUMBER,
    FIR_CONCEPT_RE,
    IPC_TO_BNS_CROSSWALK,
    RAPE_BNS_SECTION_NUMBERS,
    RAPE_CONCEPT_RE,
    THEFT_BNS_SECTION_NUMBER,
    THEFT_CONCEPT_RE,
    SmartQueryRewriter,
)
from app.rag.schedule_forms import ScheduleFormIntent, parse_schedule_form_query
from app.rag.section_tag_audit import trim_to_section
from app.rag.source_trust import is_flagged_duplicate_source, prefer_trusted_sources
from app.rag.vector_store import MongoVectorStore, VectorStore
from app.schemas.common import RetrievedChunk

log = structlog.get_logger(__name__)

# Per-request retrieval timing fields added to `stage_timings_ms`; semantics
# are documented in `app.rag.retrieval_timing`. Always present (0.0 when the
# stage did not run, e.g. a retrieval-cache hit) so consumers see a stable shape.
RETRIEVAL_LEG_TIMING_KEYS = (
    "embedding_retrieval_ms",
    "bm25_retrieval_ms",
    "bm25_generation_refresh_ms",
    "bm25_generation_refresh_blocking_ms",
    "retrieval_total_ms",
)

# A direct citation ("Section 318 of the Bharatiya Nyaya Sanhita") names one exact
# provision -- similarity search is structurally the wrong tool for it. An act's own
# operative text never repeats its own name, so neither BM25 nor embedding similarity
# can rank that act's own section highly against this exact query shape; a
# cross-referencing document that DOES mention the act by name (e.g. BNSS citing BNS
# sections throughout) dominates instead. Confirmed live against the corpus: BNS
# Section 318's own chunk ranked #120/821 on BM25 and #197/200 on embedding cosine
# for "What is Section 318 of the Bharatiya Nyaya Sanhita?" -- both outside either
# leg's candidate pool, so it never reached RRF, reranking, or the LLM. An exact
# metadata filter sidesteps similarity scoring for this query shape entirely.
#
# Deliberately requires the Act to be NAMED alongside the section number ("... of
# <Act>"), not just a bare "Section <N>" -- every Act in the corpus numbers its own
# provisions independently (BNS, the GST Act, the Special Marriage Act, and the
# Domestic Violence Act each have their own "Section 2"), so a bare number carries no
# Act information at all. Confirmed live (historical bug, since fixed): gating this
# floor on a bare-number pattern floored EVERY retrieved chunk's score unconditionally
# once a bare "Section 2" was seen, including a GST/Consumer/Special-Marriage-Act
# chunk that only happened to be *retrieved*, not one whose OWN section_number
# actually matched -- making every candidate indistinguishable downstream. This regex
# stays scoped to the named-Act shape only, applying its filter+floor to every
# retrieved result unconditionally (safe here specifically because the Mongo/BM25
# filter above already constrains `results` to matching chunks before this runs).
# Phase 8 "Section-Number-Aware Retrieval" adds a SEPARATE, narrower mechanism below
# for the bare-number case that doesn't repeat that mistake -- see `_apply_section_
# number_floor`: it floors (or merges in) only the specific chunks whose OWN
# `section_number` metadata equals the parsed number, chunk by chunk, never the whole
# candidate pool by query shape alone.
_FUZZY_NEW_CODE_NAMES = (
    r"BNSS|BNS|BSA"
    r"|Bhar[a]?tiya\s+Nyay[a]?\s+Sanhita"
    r"|Bhar[a]?tiya\s+Nag[a]?rik\s+Suraksha\s+Sanhita"
    r"|Bhar[a]?tiya\s+Sakshy[a]?\s+Adhiniyam"
)


def _canonical_new_code(act: str) -> str:
    """BNS / BNSS / BSA for a (possibly misspelled) spelled-out new code, else `act`."""
    lowered = act.lower()
    if lowered in {"bns", "bnss", "bsa"}:
        return lowered.upper()
    if lowered.startswith("bhar"):
        if "nyay" in lowered:
            return "BNS"
        if "nag" in lowered:
            return "BNSS"
        if "sakshy" in lowered:
            return "BSA"
    return act


_NAMED_SECTION_CITATION_PATTERNS = (
    # Short-form citation, including the common one-edit "secton" typo:
    # "section 23 of BNS", "secton 23 BNS", "sec. 173 under BNSS".
    # This must be an exact resolver, not a semantic-search hint.
    re.compile(
        r"\b(?:section|secton|sec\.?)\s+(?P<number>\d{1,4}[A-Z]{0,2})\s+"
        # `(?:the\s+)?` added (Part 46): "Section 26 of the BNS" previously
        # fell through this pattern entirely -- "of"/"under" only ever
        # consumed a single following word, so the literal "the" sitting
        # between it and the Act abbreviation broke the match. Confirmed
        # live: that exact phrasing then matched NONE of this module's other
        # three citation patterns either (all either require the Act BEFORE
        # the number, or a full Act name ending in "Act"/"Sanhita"/etc., not
        # a bare abbreviation) nor `app.intent.detector.parse_section_lookup`
        # 's own explanatory-filler fallback (its trailing-text check only
        # recognises Hindi/Hinglish filler words, and "provide?" is plain
        # English) -- so the query got ZERO Act-identity protection at all
        # and fell straight through to the unscoped hybrid leg, surfacing a
        # Maharashtra Land Revenue Code chunk for a BNS question.
        # TPA/Contract/Consumer added (2026-09-29, Q22-class regression
        # second wave): confirmed live, "Contract Act Section 74"/"TPA
        # Section 54" fell through every citation pattern in this tuple --
        # this closed vocabulary previously had no entry for these three
        # Acts at all, so the query reached the conversation classifier with
        # no citation signal and was misclassified as Document Analysis/
        # Draft Generation by its own unrelated keyword patterns (see
        # `app.services.chat_service._dispatch_conversation_intent`'s own
        # citation-first guard, added alongside this). `Contract(?:\s+Act)?`/
        # `Consumer(?:\s+Act)?` mirror the existing `RTI(?:\s+Act)?` idiom --
        # kept in sync with `app.rag.retriever._ACT_ABBREVIATION_TO_
        # METADATA_NAMES`'s "CONTRACT"/"CONTRACT ACT"/"CONSUMER"/"CONSUMER
        # ACT"/"TPA" keys just above, and with `app.intent.detector.
        # ACT_FULL_NAME_TO_ABBREVIATION`'s own "contract act"/"consumer
        # act"/"transfer of property act" entries.
        r"(?:(?:of|under)\s+(?:the\s+)?)?(?P<act>BNSS|BNS|BSA|IPC|CrPC|CPC|NI\s+Act|IT\s+Act|RTI(?:\s+Act)?|TPA|Contract(?:\s+Act)?|Consumer(?:\s+Act)?)\b",
        re.IGNORECASE,
    ),
    # "Section 138 of the Negotiable Instruments Act" and the equally
    # ordinary "Section 138 Negotiable Instruments Act explain karo".
    #
    # QA retest 2026-09-24 (T072/T074, from
    # `QA_REPORT_100Q_RETEST_20260924.md` section 7 item 6): the whole
    # pattern is `re.IGNORECASE`, which also relaxes the `[A-Z]` anchor that
    # is supposed to mark where the ACT NAME starts -- so on a query with a
    # lowercase topical phrase between the section number and the real Act
    # name ("Section 138 cheque dishonour Negotiable Instruments Act"), the
    # non-greedy `act` group had nowhere case-sensitive to stop and swallowed
    # the topic words too, capturing "cheque dishonour Negotiable Instruments
    # Act" as the "Act name". That garbled string doesn't match any real
    # `act_name`/`source_document` metadata, so the `act_name`-filtered
    # search below found 0 candidates, AND `find_named_section`'s own
    # `requested_tokens <= identity_tokens` check (which needs every token of
    # the SUPPLIED act name to appear in the chunk's identity) rejected the
    # real Negotiable Instruments Act chunks too, because "cheque"/
    # "dishonour" aren't in that document's filename. Confirmed live: this
    # query retrieved an unrelated Maharashtra Court Fees Act "Section 138"
    # ahead of the real Negotiable Instruments Act one, matching the QA
    # report's exact complaint. `(?-i: ... )` makes only this anchor
    # case-sensitive again (the rest of the pattern, and the OTHER citation
    # pattern below -- which matches a fixed enumerated list of Act names
    # instead of "any capitalized run," so it never had this problem --
    # keep working case-insensitively) -- a genuine Act name is always
    # written capitalized in practice, so requiring a real capital letter to
    # start the capture is precision, not a new failure mode: a query with no
    # capitalized Act name simply fails to match here (as it always could)
    # and falls through to the ordinary hybrid search that already ran.
    re.compile(
        r"\bsection\s+(?P<number>\d{1,4}[A-Z]{0,2})\s+(?:of\s+(?:the\s+)?)?"
        # Up to 4 case-sensitively-LOWERCASE filler words ("cheque
        # dishonour") may sit between the number and the Act name -- kept
        # non-greedy and bounded so it tries the shortest skip first (zero
        # filler words, matching the original adjacent-Act-name shape
        # unchanged) and can never run away across an unrelated capitalized
        # word much later in a long query.
        r"(?-i:(?:[a-z]+\s+){0,4}?(?P<act>[A-Z][A-Za-z ]*?(?:Act|Sanhita|Adhiniyam|Code)))\b",
        re.IGNORECASE,
    ),
    # "Negotiable Instruments Act Section 138 ..." -- the form used in the
    # failed manual-testing turn.  Previously this fell into an Act-agnostic
    # section search and mixed CGST and unrelated same-numbered provisions
    # into both the prompt and the visible Sources list.
    re.compile(
        r"\b(?P<act>(?:Negotiable\s+Instruments|Information\s+Technology|Consumer\s+Protection|"
        r"Hindu\s+Marriage|Domestic\s+Violence|Right\s+to\s+Information|Indian\s+Contract|"
        r"Transfer\s+of\s+Property|Central\s+Goods\s+and\s+Services\s+Tax|Companies)\s+Act|"
        r"Bharatiya\s+(?:Nyaya|Nagarik\s+Suraksha)\s+Sanhita|Bharatiya\s+Sakshya\s+Adhiniyam)\s+"
        r"section\s+(?P<number>\d{1,4}[A-Z]{0,2})\b",
        re.IGNORECASE,
    ),
    # Abbreviation NAMED BEFORE the section number ("RTI Act Section 6
    # application procedure", "BSA section 39 expert opinion kya hai", "BNSS
    # sec 38 right to advocate explain"). Pattern 1 above only matches the
    # opposite order ("Section N of BNS"); this order was previously left
    # entirely to `parse_section_lookup`/`parse_section_lookup_act`'s own
    # fallback chain in `app.intent.detector`, which (a) requires a Hindi/
    # Hinglish explanatory filler word ("kya hai") somewhere in the TRAILING
    # text and (b) has no "RTI" entry in its Act vocabulary at all. Confirmed
    # live (2026-09-29 QA regression): "RTI Act Section 6 application
    # procedure" (ordinary English trailing text, no filler word) and "RTI
    # section 8 exemptions kya hain" (RTI simply unrecognised) both fell
    # through undetected to the Act-agnostic hybrid search. `.search()`-based
    # like every pattern above, so trailing text of any shape/language never
    # matters here the way it does for `app.intent.detector`'s whole-message
    # patterns.
    re.compile(
        r"\b(?P<act>BNSS|BNS|BSA|IPC|CrPC|CPC|NI\s+Act|IT\s+Act|RTI(?:\s+Act)?|TPA|Contract(?:\s+Act)?|Consumer(?:\s+Act)?)\b"
        r"\s*(?:ki|ka|ke|की|का|के)?\s*(?:section|secton|sec\.?|धारा)\s+(?P<number>\d{1,4}[A-Z]{0,2})\b",
        re.IGNORECASE,
    ),
    # AUD-012: the Act NAME directly followed by the number, with no "section"
    # keyword, anywhere in a sentence -- "punishment for chating under bharatiya
    # nyay sanhita 318", "bnss 482 anticpatory bail explan". Tolerates the
    # common spelling variants of the three new codes (Bhartiya / Nyay /
    # Nagrik). Numbers are limited to 3 digits so the Act's year ("Bharatiya
    # Nyaya Sanhita 2023") can never be read as a section.
    re.compile(
        rf"\b(?P<act>{_FUZZY_NEW_CODE_NAMES})\s+(?:(?:section|sec\.?|no\.?)\s*)?"
        r"(?P<number>\d{1,3}[A-Z]{0,2})\b",
        re.IGNORECASE,
    ),
    # ... and the keyword-first order with a lowercase / misspelled full name:
    # "section 318 of bharatiya nyay sanhita chating punishment".
    re.compile(
        r"\b(?:section|secton|sec\.?)\s+(?P<number>\d{1,3}[A-Z]{0,2})\s+(?:of|under)\s+(?:the\s+)?"
        rf"(?P<act>{_FUZZY_NEW_CODE_NAMES})\b",
        re.IGNORECASE,
    ),
)

# The last two patterns above are the typo-tolerant ones (AUD-012).
_FIRST_FUZZY_PATTERN_INDEX = len(_NAMED_SECTION_CITATION_PATTERNS) - 2

_ARTICLE_CITATION_RE = re.compile(r"\barticle\s+(?P<number>\d{1,3}[A-Z]?)\b", re.IGNORECASE)


def _named_section_citation(query: str) -> tuple[str, str] | None:
    for index, pattern in enumerate(_NAMED_SECTION_CITATION_PATTERNS):
        match = pattern.search(query)
        if match:
            number = match.group("number").upper()
            act = match.group("act").strip()
            if index >= _FIRST_FUZZY_PATTERN_INDEX:
                # Only the typo-tolerant patterns canonicalise; the earlier ones
                # keep returning the Act exactly as the user wrote it.
                act = _canonical_new_code(act)
            # QA pass 2026-10-05: "What is IPC Section 420?" matched this
            # citation shape literally -- (number="420", act="IPC") -- and
            # that literal pair then drove the REST of `retrieve()` (the
            # `filters.setdefault("section_number", ...)` a few lines below
            # this function's call site, scoping the entire hybrid search to
            # section_number="420" regardless of Act). IPC was repealed and
            # replaced by BNS/BNSS/BSA; its section numbers do not carry
            # over, so that filter matched only OTHER unrelated Acts' own,
            # coincidentally-same-numbered Section 420s (confirmed live:
            # BNSS, the Companies Act, and the Maharashtra Municipal
            # Corporations Act each have an unrelated "420."), while the
            # actually-correct BNS Section 318 ("Cheating") was excluded by
            # that same filter and never seen at all.
            # `parse_section_lookup`/`parse_section_lookup_act` (used
            # elsewhere in this same function, a few lines below) are
            # already crosswalk-aware for exactly this case -- this makes
            # THIS entry point agree with them instead of racing it: a
            # verified crosswalk entry always wins over the literal IPC
            # number, and an IPC section with NO verified crosswalk falls
            # through to returning the literal pair unchanged (the existing,
            # disclosed-gap behavior for an unmapped legacy citation).
            if act.upper() == "IPC":
                crosswalk = IPC_TO_BNS_CROSSWALK.get(number.lower())
                if crosswalk:
                    bns_section, _topic = crosswalk
                    return bns_section, "BNS"
            return number, act
    return None


# A metadata-exact section match is more authoritative than any similarity score --
# flooring here (before reranker.rerank()'s 0.75x blend) guarantees the chunk clears
# both chat_service.py's 0.08 fallback gate and 0.12 relevance gate, without touching
# chat_service.py. Verified live: floor of 0.65 -> post-rerank scores of 0.5675-0.8775
# across 8 section-citation test queries. Reused by the bare-number path below.
_EXACT_SECTION_SCORE_FLOOR = 0.65

# A question about WHEN an Act commenced. The Act's own Gazette text defers to a
# date the Central Government appoints, so such a question also needs the separate
# commencement notification (see `LegalRetriever._attach_commencement_notifications`).
# A notification cited by its order number ("S.O. 848(E)", "G.S.R. 123(E)").
_NOTIFICATION_CITATION_RE = re.compile(
    r"\b(?P<prefix>S\.?\s?O\.?|G\.?\s?S\.?\s?R\.?)\s*(?P<number>\d{1,5})\s*\(\s*E\s*\)",
    re.IGNORECASE,
)
_COMMENCEMENT_CUE_RE = re.compile(
    r"\b(?:commencement|come[s]?\s+into\s+(?:force|effect|operation)|came\s+into\s+"
    r"(?:force|effect|operation)|effective\s+date|date\s+of\s+(?:enforcement|commencement)"
    r"|enforced|implemented|implementation|in\s+force)\b",
    re.IGNORECASE,
)

# `parse_section_lookup_act` returns the ABBREVIATION a query named (e.g.
# "BNS"), but the corpus's own `act_name` metadata never stores abbreviations
# -- confirmed live via `embeddings_metadata.distinct("metadata.act_name")`
# against the real corpus (18 distinct values, checked directly, not
# guessed): "The Bharatiya Nyaya Sanhita", "The Bharatiya Nagarik Suraksha
# Sanhita" (also inconsistently stored as bare "Suraksha Sanhita" in one
# source document), "The Bharatiya Sakshya Adhiniyam", "Negotiable
# Instruments Act" / "The Negotiable Instruments Act", etc. Only Acts this
# corpus actually indexes are listed; an abbreviation `detector.
# _ACT_ABBREVIATION` recognizes but this corpus has no chunks for (e.g.
# "CrPC", "CPC") has no entry here and falls through to the Act-agnostic
# lookup in `_apply_section_number_floor` below, same as if no Act had been
# named -- never a hard failure for an Act this corpus doesn't cover.
_ACT_ABBREVIATION_TO_METADATA_NAMES: dict[str, list[str]] = {
    # Confirmed live (2026-08-25): BNS's own `act_name` metadata never
    # actually stored "The Bharatiya Nyaya Sanhita" at all -- the corpus's
    # two BNS-content documents stored "Bhartiya Nyay Sanhita" (a 22-chunk
    # FAQ) and, after a corrupted-metadata backfill fix, "Bharatiya Nyaya
    # Sanhita" (the 189-chunk document actually containing bare-act text) --
    # so this Act-scoped filter had silently matched zero chunks and always
    # fallen through to the unscoped, ambiguous lookup below. All three
    # spelling variants actually seen in the corpus are listed so a future
    # re-ingest under any of them still resolves correctly.
    # "BHARA TIY A NY A Y A SANHITA" added 2026-09-16: a fourth real variant
    # (237 chunks, the corpus's actual full BNS penal-code document --
    # theft, rape, murder, all core offences -- confirmed live via
    # `distinct("metadata.act_name")` scoped to that document's own
    # `source_document`), missed by the original three-variant sweep above
    # because that scan predates this document's approval out of
    # `needs_review`.
    "BNS": [
        "The Bharatiya Nyaya Sanhita",
        "Bharatiya Nyaya Sanhita",
        "Bhartiya Nyay Sanhita",
        "BHARATIYA NYAYA SANHITA",
        "BHARA TIY A NY A Y A SANHITA",
    ],
    # Confirmed live (2026-09-14): the same class of gap as BNS's own three
    # variants above, this time for BNSS -- a `distinct("metadata.act_name")`
    # regex scan for "suraksha" turned up FIVE real corpus values, only two
    # of which were listed here. The single biggest one by chunk count,
    # "THE BHARA TIY A NAGARIK SURAKSHA SANHITA" (405 chunks, a garbled-
    # spacing ingest artifact, not a typo introduced here), was completely
    # unmatched -- every exact `act_name`-scoped BNSS section lookup was
    # silently missing it. This is exactly what caused BNSS Section 173 (the
    # FIR-registration provision, see `FIR_CONCEPT_RE` below) to be
    # unreachable via the Act-scoped path: its one `document_status=active,
    # review_status=approved` chunk is tagged under this exact garbled
    # variant. Deliberately excludes "THE MAHARASHTRA SURAKSHA DAL ACT",
    # which also matched the regex scan but is a genuinely unrelated Act.
    "BNSS": [
        "The Bharatiya Nagarik Suraksha Sanhita",
        "Bharatiya Nagarik Suraksha Sanhita",
        "Suraksha Sanhita",
        "THE BHARA TIY A NAGARIK SURAKSHA SANHITA",
        "Chapter XIII of the Bharatiya Nagarik Suraksha Sanhita",
    ],
    # "Bharatiya Sakshya Adhiniyam" (bare, no "The") confirmed live as the
    # `act_name` on `The_Bhara_Tiy_A_Sakshy_A_Adhiniy_Am_2023_6.pdf` (79
    # chunks, `needs_review`) -- registered even though that document is not
    # currently approved, matching this dict's existing practice for BNS's
    # own multiple spelling variants, and needed so this bare spelling is
    # itself a member of the list `_ACT_ABBREVIATION_TO_CANONICAL_NAME["BSA"]`
    # (used to overwrite an exact heading match's `act_name`) actually names.
    "BSA": ["The Bharatiya Sakshya Adhiniyam", "Bharatiya Sakshya Adhiniyam"],
    # Confirmed live via `distinct("metadata.act_name")`: three real corpus
    # variants across two approved source documents (`The_Right_To_
    # Information_Act_2005_2.pdf`, `RTI_Act_2005_Official_Amended.pdf`).
    # Both keys registered (bare "RTI" and "RTI ACT") because
    # `_NAMED_SECTION_CITATION_PATTERNS`' new abbreviation-first pattern
    # captures either "RTI" or "RTI Act" as the literal Act text depending on
    # whether the query included the word "Act" -- see that pattern's own
    # comment.
    "RTI": [
        "Right to Information Act",
        "The Right to Information Act",
        "THE RIGHT TO INFORMATION ACT",
    ],
    "RTI ACT": [
        "Right to Information Act",
        "The Right to Information Act",
        "THE RIGHT TO INFORMATION ACT",
    ],
    # "CONTRACT ACT" registered alongside bare "CONTRACT" for the same
    # reason "RTI ACT" is registered alongside "RTI" above: the abbreviation-
    # first citation pattern's `Contract(?:\s+Act)?` alternative captures
    # either "Contract" or "Contract Act" as the literal text depending on
    # whether the query included the word "Act" ("Contract Act Section 74"
    # vs a bare "Contract Section 74").
    "CONTRACT": ["THE INDIAN CONTRACT ACT", "The Indian Contract Act", "Indian Contract Act"],
    "CONTRACT ACT": ["THE INDIAN CONTRACT ACT", "The Indian Contract Act", "Indian Contract Act"],
    "NI ACT": ["Negotiable Instruments Act", "The Negotiable Instruments Act"],
    # Confirmed live (QA pass 2026-09-28): two approved source documents,
    # each covering a different subset of sections (TRANSFER_OF_PROPERTY_
    # 1882_Official.pdf has ss.41/52/54; The_Transfer_Of_Property_Act_1882_5.
    # pdf additionally has ss.105/107/123/124) -- both variant act_name
    # spellings are listed so either document's chunks resolve.
    #
    # Part 28 continuation (2026-09-29): "Chapter V of Transfer of Property
    # Act" was PREVIOUSLY listed here too, but confirmed live it was never a
    # genuine TPA act_name variant at all -- it was a completely different
    # document (the Maharashtra Tenancy and Agricultural Lands (Vidarbha
    # Region) Act, 1958, whose own Section 5 is titled "Application of
    # Chapter V of Transfer of Property Act") mislabeled at ingestion.
    # Registering it here as a TRUSTED TPA variant is exactly what let that
    # mislabeled document's own unrelated Section 54 ("Rights of tenants to
    # be heritable") sit in the same trusted pool as genuine TPA Section 54
    # ("'Sale' defined") for an "agreement to sell" query -- `_reject_
    # confirmed_wrong_act` cannot exclude a chunk whose act_name is
    # registered as belonging to the SAME act_key it is being checked
    # against. Fixed at the source (`scripts/kb_metadata_audit.py`'s new
    # `_repair_tpa_tenancy_mislabel`, applied live -- 193 chunks corrected to
    # their real Act name, confirmed zero chunks anywhere still carry this
    # string) and removed here; see "MAHARASHTRA TENANCY" below for its own,
    # separate, correctly-scoped registration.
    "TPA": ["THE TRANSFER OF PROPERTY ACT", "Transfer of Property Act"],
    # "CONSUMER ACT" registered alongside bare "CONSUMER" -- same "RTI ACT"
    # reasoning as "CONTRACT ACT" above, for the common colloquial short form
    # "Consumer Act" (dropping "Protection").
    "CONSUMER": ["THE CONSUMER PROTECTION ACT"],
    "CONSUMER ACT": ["THE CONSUMER PROTECTION ACT"],
    "REGISTRATION": ["THE REGISTRATION ACT", "Indian Registration Act"],
    "HINDU SUCCESSION": ["THE HINDU SUCCESSION ACT"],
    # Part 28 continuation (wrong-source blocking pass, 2026-09-28): confirmed
    # live and repaired via `scripts/kb_metadata_audit.py`'s new `_repair_cpc_
    # maharashtra_mislabel` -- 697 approved chunks of the real, central Code
    # of Civil Procedure, 1908 were tagged under a scraper page-header
    # artifact ("GOVERNMENT OF MAHARASHTRA LAW AND JUDICIARY DEPARTMENT Act")
    # until that repair ran; this is the post-repair act_name.
    "CPC": ["The Code of Civil Procedure, 1908"],
    # Confirmed live and repaired via the same script's new `_repair_posh_
    # untagged` -- 32 approved chunks of the real POSH Act 2013 text had
    # act_name=None (never set) until that repair ran.
    "POSH": [
        "The Sexual Harassment of Women at Workplace (Prevention, Prohibition and Redressal) Act, 2013"
    ],
    # Not a routing target (no `CONCEPT_SECTION_RULES` entry maps TO this
    # key) -- registered here purely so `_reject_confirmed_wrong_act` can
    # recognise a Motor Vehicles Act chunk as a CONFIRMED, different, known
    # Act and correctly exclude it when a different act_key (e.g.
    # "REGISTRATION") is what the question actually needs. Confirmed live:
    # 314 approved chunks across these three central-Act spelling variants
    # (the Maharashtra/Orissa/UP *taxation* variants are genuinely separate
    # state Acts and deliberately excluded from this family).
    "MOTOR VEHICLES": ["Motor Vehicles Act", "OF MOTOR VEHICLES ACT", "THE MOTOR VEHICLES ACT"],
    # Confirmed live and repaired via the same script's new `_repair_the_
    # code_mislabel` -- 45/91/185 approved chunks respectively had a shared
    # truncated act_name ("THE CODE") until that repair ran. Not currently a
    # `CONCEPT_SECTION_RULES` routing target (unlike the exact-section
    # registrations above, this corpus's own section-number tagging for
    # these two Codes shows the same overlap-chunk drift seen elsewhere --
    # e.g. Section 6 "on Wages" is a table-of-contents fragment, not real
    # operative text -- so an exact section number was deliberately NOT
    # guessed at; registered here only so `_reject_confirmed_wrong_act`
    # recognises them as known, audited Acts).
    "WAGES": ["The Code on Wages, 2019"],
    "SOCIAL SECURITY": ["The Code on Social Security, 2020"],
    # Not a routing target -- registered purely so `_reject_confirmed_wrong_
    # act` recognises this now-correctly-labeled Act (see the TPA entry's own
    # comment above for the mislabel this corrects) as a KNOWN, different Act
    # from TPA, so a future ingestion regression re-introducing the same
    # mislabel is still caught even if this specific repair is ever reverted.
    "MAHARASHTRA TENANCY": [
        "The Maharashtra Tenancy and Agricultural Lands (Vidarbha Region) Act, 1958"
    ],
    # Task 3, "16 failures" regression (2026-09-29): "IT Act" was recognised
    # by `_NAMED_SECTION_CITATION_PATTERNS`/`app.intent.detector.
    # _ACT_ABBREVIATION` as a citation shape but had NO entry here at all --
    # a query naming it got no `act_name` filter whatsoever and fell
    # straight to the unscoped Act-agnostic search. Confirmed live: this
    # corpus holds the PRINCIPAL Act (`IT_Act_2000_India_Code.pdf`,
    # `act_name="THE INFORMATION TECHNOLOGY ACT"`, document_key
    # "information-technology-act-2000") as a SEPARATE, distinctly-named
    # document from the AMENDING Act (`IT_Amendment_Act_2008_MeitY_
    # Scanned.pdf`, `act_name="Information Technology Act"`, document_key
    # "information-technology-amendment-act-2008") -- and the amending
    # Act's own clause numbering collides with the principal Act's
    # substantive section numbers for an entirely different reason: its own
    # "43." is literally "43. In section 82 of the principal Act--(a) for
    # the marginal heading..." (an amendment CLAUSE that edits the
    # principal Act's Section 82), not the principal Act's own well-known
    # Section 43 ("penalty for damage to computer, computer system, etc").
    # A bare "IT Act Section 43" means the PRINCIPAL Act's own Section 43 by
    # any ordinary reading, so only the principal Act's own confirmed
    # variant is registered here -- see "IT AMENDMENT ACT" immediately below
    # for the amending Act's own, separate, correctly-scoped registration
    # (the SAME generic principal-vs-amending pattern this task asks be
    # applied everywhere, reusing the identical "known Act, wrong Act"
    # mechanism `_chunk_matches_named_act`'s hardening already enforces for
    # any two registered-but-distinct act_keys -- not a special case for the
    # IT Act specifically).
    "IT ACT": ["THE INFORMATION TECHNOLOGY ACT"],
    # `IT_CERTIFYING_AUTHORITIES_RULES_2000_Official.pdf` (subordinate
    # RULES made under the Act, not the Act itself) shares this exact same
    # act_name string live -- confirmed via `distinct("metadata.act_name")`
    # scoped to that document. Registering it under the amending Act's own
    # key (rather than leaving it unregistered) means a confirmed-different-
    # Act chunk is never silently treated as "not yet audited" (the
    # `_reject_confirmed_wrong_act` denylist's own weaker default) -- both
    # documents are explicitly known to be NOT the principal Act.
    "IT AMENDMENT ACT": ["Information Technology Act"],
    # Confirmed live 2026-10-12 via `distinct("metadata.act_name")` scoped to each
    # Act's own source document; targets of `CONCEPT_SECTION_RULES` entries.
    "HINDU MARRIAGE": ["Hindu Marriage Act"],
    "DV ACT": ["THE PROTECTION OF WOMEN FROM DOMESTIC VIOLENCE ACT"],
    "DOWRY": ["THE DOWRY PROHIBITION ACT"],
    "EVIDENCE": ["THE INDIAN EVIDENCE ACT"],
    # Distinct from "Jammu and Kashmir Constitution Act", which must not match.
    "CONSTITUTION": ["The Constitution of India"],
}

_ACT_ABBREVIATION_TO_CANONICAL_NAME: dict[str, str] = {
    # These legacy PDFs have OCR-split Act names in both metadata and source
    # filenames.  `find_named_section` deliberately verifies source identity,
    # so use the identity actually stored in the existing index here.
    "BNS": "BHARA TIY A NY A Y A SANHITA",
    # Part 46: was "BHARA TIY A NAGARIK SURAKSHA SANHITA" (no "THE " prefix)
    # -- not itself a member of `_ACT_ABBREVIATION_TO_METADATA_NAMES["BNSS"]`
    # below, which only registers the "THE "-prefixed spelling actually
    # confirmed live on `BNSS_2023_Official_Gazette.pdf`'s 405 chunks. Every
    # exact heading-match chunk for a bare "BNSS" query got its `act_name`
    # overwritten to this canonical value (see the heading-match loop in
    # `retrieve()`), so the mismatch meant a correctly-found, exact BNSS
    # Section 36/187 chunk could never satisfy a literal `in known_variants`
    # check anywhere else in this module.
    "BNSS": "THE BHARA TIY A NAGARIK SURAKSHA SANHITA",
    "CONTRACT": "Indian Contract Act",
    "NI ACT": "Negotiable Instruments Act",
    "BSA": "Bharatiya Sakshya Adhiniyam",
    "RTI": "Right to Information Act",
    "RTI ACT": "Right to Information Act",
    # Meaningful tokens "transfer"+"property" appear in both approved source
    # filenames (see above), so this single identity resolves either one.
    "TPA": "Transfer of Property Act",
    "CONSUMER": "Consumer Protection Act",
    # "1908" is load-bearing: several OTHER, genuinely different Registration
    # Acts are approved in this corpus under different years/states
    # (Societies Registration Act, Maharashtra Nursing Homes Registration
    # Act, ...) and their filenames also contain the bare token
    # "registration" -- confirmed live, dropping the year let
    # `find_named_section`'s token-subset check match those unrelated Acts.
    "REGISTRATION": "The Registration Act, 1908",
    "HINDU SUCCESSION": "Hindu Succession Act",
    "WAGES": "The Code on Wages, 2019",
    "CPC": "The Code of Civil Procedure, 1908",
    "POSH": "The Sexual Harassment of Women at Workplace (Prevention, Prohibition and Redressal) Act, 2013",
    "IT ACT": "THE INFORMATION TECHNOLOGY ACT",
    "IT AMENDMENT ACT": "Information Technology Act",
    "HINDU MARRIAGE": "Hindu Marriage Act",
    "DV ACT": "Protection of Women from Domestic Violence Act",
    "DOWRY": "Dowry Prohibition Act",
    "MOTOR VEHICLES": "Motor Vehicles Act",
    "EVIDENCE": "Indian Evidence Act",
    "CONSTITUTION": "The Constitution of India",
}

_TRUSTED_SOURCE_DOCUMENTS_BY_ACT: dict[str, frozenset[str]] = {
    "TPA": frozenset(
        {"The_Transfer_Of_Property_Act_1882_5.pdf", "TRANSFER_OF_PROPERTY_1882_Official.pdf"}
    ),
    "REGISTRATION": frozenset({"The_Registration_Act_1908_5.pdf"}),
    "POSH": frozenset({"POSH_ACT_2013_Official.pdf"}),
    "CPC": frozenset(
        {
            "CPC_1908_Official.pdf",
            "CPC_1908_Full_Text_With_Orders_India_Code.pdf",
            "mh_acts_1908.05_code-of-civil-procedure-1908-in-its-application-of-the-state.pdf",
        }
    ),
}


def _keep_trusted_act_sources(chunks: list[RetrievedChunk], act_key: str) -> list[RetrievedChunk]:
    trusted = _TRUSTED_SOURCE_DOCUMENTS_BY_ACT.get(act_key)
    if not trusted:
        return chunks
    return [
        chunk for chunk in chunks if str(chunk.metadata.get("source_document") or "") in trusted
    ]


_MAX_EXTRA_ACT_CONCEPT_RULES = 2
_EXTRA_ACT_CHUNKS = 3


def _additional_concept_rules(
    query: str, primary: tuple[str, tuple[str, ...]] | None
) -> list[tuple[str, tuple[str, ...]]]:
    """Concept rules of OTHER Acts that the raw `query` also matches.

    A rule of the same Act as `primary` is ignored (several BNS offences in one
    question are already one multi-section rule's business). At most
    `_MAX_EXTRA_ACT_CONCEPT_RULES` extras, first match per Act, in table order.
    """
    if primary is None:
        return []
    seen = {primary[0]}
    extras: list[tuple[str, tuple[str, ...]]] = []
    for pattern, act_key, section_numbers, _expansion in CONCEPT_SECTION_RULES:
        if act_key in seen or not pattern.search(query):
            continue
        seen.add(act_key)
        extras.append((act_key, section_numbers))
        if len(extras) == _MAX_EXTRA_ACT_CONCEPT_RULES:
            break
    return extras


def _merge_multi_act_results(
    primary: list[RetrievedChunk], extras: list[list[RetrievedChunk]], top_k: int
) -> list[RetrievedChunk]:
    """`primary` plus the leading chunks of each extra Act, within `top_k`.

    The extra Acts get reserved slots (a long primary Act must not crowd the
    second Act out, which is the failure this exists for); the primary Act
    keeps whatever room is left, but never less than one chunk.
    """
    seen = {chunk.chunk_id for chunk in primary}
    added: list[RetrievedChunk] = []
    for chunks in extras:
        fresh = [chunk for chunk in chunks if chunk.chunk_id not in seen][:_EXTRA_ACT_CHUNKS]
        seen.update(chunk.chunk_id for chunk in fresh)
        added.extend(fresh)
    if not added:
        return primary
    return primary[: max(1, top_k - len(added))] + added


# Multi-Act disambiguation for a BARE section number (no Act named, no
# abbreviation matched by `parse_section_lookup_act` either -- e.g. plain
# "Section 2"). Unlike `_ACT_ABBREVIATION_TO_METADATA_NAMES` above, this is
# never used as a hard `find_by_section_number` filter (no corpus-exact-value
# verification has been done for these terms) -- only as a soft, substring
# tie-breaker among chunks the Act-agnostic lookup already returned, so a
# wrong or partial match can never hide the correct chunk, only fail to
# prefer it (leaving the pre-existing flat-tie behavior). Reuses
# `EntityExtractor.act_terms` verbatim -- the same vocabulary this app
# already uses elsewhere to recognize an Act mention in free text.
_ACT_HINT_TERMS: tuple[str, ...] = (
    "Bharatiya Nyaya Sanhita",
    "Bharatiya Nagarik Suraksha Sanhita",
    "Bharatiya Sakshya Adhiniyam",
    "Consumer Protection Act",
    "Information Technology Act",
    "Indian Contract Act",
    "Companies Act",
    "Transfer of Property Act",
    "Negotiable Instruments Act",
    "Hindu Marriage Act",
    "Domestic Violence Act",
    "RTI Act",
    "Code of Civil Procedure",
    "Registration Act",
    "Sexual Harassment of Women at Workplace",
)
_ACT_HINT_SCORE_BONUS = 0.03

# A chunk holding only a heading stub ("Section 16", "Section 9. Amendment") carries
# no law, yet short text scores well against nearly any short query, so ~225 such
# chunks (confirmed live 2026-10-12) sat in almost every top-10 and took two of the
# reranker's six slots. They are dropped from the fused hybrid candidates only;
# exact section lookups never go through this path.
MIN_CONTENT_CHARS = 40


def without_stub_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    return [chunk for chunk in chunks if len((chunk.text or "").strip()) >= MIN_CONTENT_CHARS]


# Colloquial/topical phrasing that names no Act but unambiguously implies one
# -- "cheque bounce hone ke baad Section 138 ke andar kya hota hai?" never
# says "Negotiable Instruments Act", yet is exactly as unambiguous to a
# person as if it had. Before this project's corpus grew to include hundreds
# of State Acts (each with its own numbered sections), a bare "Section 138"
# rarely collided with another Act's section 138 even without a hint; once it
# did, this exact query started asking "which Act do you mean?" for one of
# the most common real questions this app gets. Checked as a fallback ONLY
# after `_ACT_HINT_TERMS` finds no literal Act name, and, like it, is a soft
# tie-breaker among chunks already returned -- never a hard filter -- so an
# imperfect or missing entry here can only fail to disambiguate, not hide the
# correct chunk.
_TOPIC_HINT_TERMS: dict[str, str] = {
    "cheque bounce": "Negotiable Instruments Act",
    "cheque bounced": "Negotiable Instruments Act",
    "cheque dishonour": "Negotiable Instruments Act",
    "cheque dishonor": "Negotiable Instruments Act",
    "dishonour of cheque": "Negotiable Instruments Act",
    "dishonor of cheque": "Negotiable Instruments Act",
    "consumer complaint": "Consumer Protection Act",
    "deficiency in service": "Consumer Protection Act",
    "unfair trade practice": "Consumer Protection Act",
    "right to information": "RTI Act",
    "cyber crime": "Information Technology Act",
    "cyber fraud": "Information Technology Act",
    "online fraud": "Information Technology Act",
    "temporary injunction": "Code of Civil Procedure",
    "civil suit jurisdiction": "Code of Civil Procedure",
    "notice before suing government": "Code of Civil Procedure",
    "document registration": "Registration Act",
    "property registration": "Registration Act",
    "internal complaints committee": "Sexual Harassment of Women at Workplace",
}


# Part 28 continuation (wrong-source blocking pass, 2026-09-28). Reverse
# index of `_ACT_ABBREVIATION_TO_METADATA_NAMES`: every metadata act_name
# variant this corpus is KNOWN to carry, lowercased, mapped back to which
# act_key owns it -- used only to recognise that a candidate chunk belongs to
# a DIFFERENT, already-audited Act than the one a query's own
# `CONCEPT_SECTION_RULES` match resolved, never to judge a chunk whose
# act_name this corpus hasn't audited at all (which is left alone -- "not yet
# confirmed" is not the same claim as "confirmed wrong").
def _build_known_act_name_to_key() -> dict[str, str]:
    index: dict[str, str] = {}
    for act_key, variants in _ACT_ABBREVIATION_TO_METADATA_NAMES.items():
        for variant in variants:
            index[variant.strip().lower()] = act_key
    return index


_KNOWN_ACT_NAME_TO_KEY: dict[str, str] = _build_known_act_name_to_key()


def _reject_confirmed_wrong_act(
    chunks: list[RetrievedChunk], expected_act_key: str
) -> list[RetrievedChunk]:
    """Drops a candidate chunk only when its OWN `act_name` metadata exactly
    matches a KNOWN, different Act this corpus is independently confirmed to
    carry (i.e. it appears as someone else's entry in `_ACT_ABBREVIATION_TO_
    METADATA_NAMES`) -- e.g. a Registration Act query must never cite the
    Motor Vehicles Act's own "registration" chunk, and a CPC query must never
    cite an unrelated Act that happens to also be approved under this corpus.

    Deliberately does NOT drop a chunk whose `act_name` is empty, missing, or
    simply not one of this corpus's audited Acts -- this is a targeted
    exclusion of a CONFIRMED wrong Act, not a general topic-relevance
    judgment call (that remains `app.rag.relevance.is_relevant_chunk`'s job,
    downstream). A caller only reaches this with `expected_act_key` set when
    a `CONCEPT_SECTION_RULES` pattern has already deterministically resolved
    which Act family the question needs.
    """
    filtered = [
        chunk
        for chunk in chunks
        if _KNOWN_ACT_NAME_TO_KEY.get(
            str(chunk.metadata.get("act_name") or "").strip().lower(), expected_act_key
        )
        == expected_act_key
    ]
    if len(filtered) != len(chunks) and settings.retrieval_debug:
        log.info(
            "rag_wrong_act_rejected",
            expected_act_key=expected_act_key,
            dropped_count=len(chunks) - len(filtered),
            dropped_act_names=[
                chunk.metadata.get("act_name") for chunk in chunks if chunk not in filtered
            ],
        )
    return filtered


# Part 46 "Exact Act + Provision Resolution": `_reject_confirmed_wrong_act`
# above only ever drops a chunk whose `act_name` matches ANOTHER Act this
# corpus has separately, positively audited (registered in
# `_ACT_ABBREVIATION_TO_METADATA_NAMES`) -- by its own documented design, it
# deliberately does nothing for a chunk whose `act_name` is some Act this
# corpus has never audited at all. That is the correct, conservative policy
# for `matched_concept_rule`'s topic-inferred routing (a real chunk's own
# `act_name` variant genuinely can be missing from this corpus's still-
# growing registry). It is the WRONG policy once a query has EXPLICITLY named
# an Act and cited a specific section: live-reproduced (2026-09-29 QA
# regression), "Explain Section 20 of BNS" fell through to the Act-agnostic
# hybrid leg below (the corpus's one real BNS document was `needs_review` at
# the time) and confidently returned the Bombay Wild Animals and Wild Birds
# Protection Act's own, completely unrelated, Section 20 -- an Act this
# corpus has never registered anywhere, so `_reject_confirmed_wrong_act`
# would not have caught it even if it were reused here unchanged. An
# EXPLICIT Act citation needs an ALLOWLIST, not a denylist: keep a chunk only
# if its own `act_name` is one of the named Act's known corpus variants, OR
# (mirroring `MongoVectorStore.find_named_section`'s own source-identity
# check, for the same unreliable-per-chunk-`act_name`-extraction reason
# documented there) the named Act's own meaningful name tokens are all
# present in the chunk's `source_document`/`source`/`act_name` identity
# string, OR the chunk carries no `act_name` at all (truly no signal either
# way -- left to the ordinary relevance gate downstream, never asserted
# wrong). A chunk with a POPULATED `act_name` that is neither a known variant
# nor identity-token-matching is a confirmed-different-or-unrelated Act and
# is dropped outright, regardless of its similarity score.
def _chunk_matches_named_act(
    chunk: RetrievedChunk,
    act_name: str,
    known_variants: list[str] | None,
) -> bool:
    chunk_act_name = chunk.metadata.get("act_name")
    if known_variants and chunk_act_name in known_variants:
        return True
    # Q22 hardening (2026-09-29): once the query's Act has resolved to a
    # KNOWN, registered abbreviation (`known_variants` populated -- e.g. BNSS
    # via `_ACT_ABBREVIATION_TO_METADATA_NAMES["BNSS"]`), a chunk whose OWN
    # `act_name` is itself a CONFIRMED variant of a DIFFERENT, already-audited
    # Act (i.e. it independently appears as someone else's entry in that same
    # dict, via `_KNOWN_ACT_NAME_TO_KEY`) must never be rescued by the loose
    # token-overlap check below -- "Bharatiya"/"Sanhita" alone are not enough
    # to treat a confirmed BNS chunk as a BNSS match just because both Acts'
    # real names share those words. Mirrors `_reject_confirmed_wrong_act`'s
    # own denylist, applied here as a hard exclusion from the ALLOWLIST
    # rather than a soft drop from an unscoped pool. Deliberately narrower
    # than that function though: only fires once THIS query's own Act is
    # itself a recognised abbreviation, so a query naming an Act this corpus
    # has no registry entry for at all (`known_variants=None`) still relies
    # on the token check alone, exactly as before. A chunk with an EMPTY or
    # genuinely unregistered `act_name` is untouched by this check and still
    # falls through to the full token-based recovery immediately below --
    # unchanged from before, and still what the IT-Act-mislabel case needs.
    if known_variants and chunk_act_name:
        owning_key = _KNOWN_ACT_NAME_TO_KEY.get(str(chunk_act_name).strip().lower())
        if owning_key is not None:
            return False
    # Deliberately does NOT early-return True for an empty/missing
    # `act_name` the way `_reject_confirmed_wrong_act` does -- that policy is
    # correct for a DENYLIST (no signal means "not yet confirmed wrong"), but
    # this is an ALLOWLIST reached only once a query has explicitly named an
    # Act, including from the unscoped Act-agnostic hybrid leg. Live-
    # reproduced: with the `act_name` filter dropped, that leg returns
    # whatever embeds/BM25-matches best across the WHOLE corpus, and a large
    # fraction of this corpus's chunks carry no `act_name` at all -- an
    # unrelated Maharashtra/UP Act's own untagged chunk would otherwise sail
    # through here on every single named-Act query. The identity-token check
    # below still uses `source_document`/`source` even when `act_name` is
    # empty, so a genuinely correct but merely act_name-unlabeled chunk (the
    # scenario this used to special-case) is still recovered whenever its
    # filename/source carries the Act's own name tokens.
    requested_tokens = {
        token
        for token in re.findall(r"[a-z0-9]+", act_name.lower())
        if token not in {"the", "act", "code", "of", "and"}
    }
    if not requested_tokens:
        return True
    identity = (
        " ".join(
            str(chunk.metadata.get(key) or "") for key in ("source_document", "source", "act_name")
        )
        .lower()
        .replace("_", " ")
    )
    identity_tokens = set(re.findall(r"[a-z0-9]+", identity))
    return requested_tokens <= identity_tokens


def _filter_to_named_act(
    chunks: list[RetrievedChunk],
    act_name: str,
    known_variants: list[str] | None,
) -> list[RetrievedChunk]:
    return [chunk for chunk in chunks if _chunk_matches_named_act(chunk, act_name, known_variants)]


def _find_act_hint(*texts: str | None) -> str | None:
    combined = " ".join(text for text in texts if text).lower()
    for term in _ACT_HINT_TERMS:
        if term.lower() in combined:
            return term
    for phrase, act in _TOPIC_HINT_TERMS.items():
        if phrase in combined:
            return act
    return None


# Words of an Act's name that carry no identity (mirrors `_chunk_matches_named_act`).
_ACT_NAME_STOPWORDS = frozenset({"the", "act", "code", "of", "and"})
# A query that is NOTHING BUT an Act's title ("Martian Penal Code", "What is the
# Hindu Marriage Act?"): no provision, no topic -- only the name.
_ACT_TITLE_ONLY_RE = re.compile(
    r"^\s*(?:(?:what|who)\s+(?:is|are|was)|explain|tell\s+me\s+about|define|describe|about"
    r"|summari[sz]e|show\s+me)?\s*(?:the\s+)?"
    r"(?P<title>(?:[a-z][a-z.'\-]*\s+){0,5}?(?:act|code|sanhita|adhiniyam|ordinance))"
    r"\s*[?.!]*\s*$",
    re.IGNORECASE,
)


def act_title_only(query: str) -> str | None:
    """The Act title when the WHOLE query is nothing but one ("Martian Penal Code"),
    else `None`."""
    match = _ACT_TITLE_ONLY_RE.match(query or "")
    return re.sub(r"\s+", " ", match.group("title")).strip() if match else None


class LegalRetriever:
    def __init__(
        self,
        embeddings: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.embeddings = embeddings or EmbeddingProvider()
        self.vector_store = vector_store or MongoVectorStore()
        self.query_rewriter = SmartQueryRewriter()

    async def rewrite_query(
        self, query: str, intent: str | None = None, context_summary: str | None = None
    ) -> str:
        with Timer("query_rewrite_latency_ms"):
            return await self.query_rewriter.rewrite(
                query, intent=intent, context_summary=context_summary
            )

    async def _is_unknown_act_only_query(self, query: str) -> bool:
        """True only when the WHOLE query is an Act title and it is proven that
        no indexed document carries one of the title's distinctive words.

        With nothing else in the query there is no topic a corpus-wide semantic
        search could usefully retrieve, and the title names nothing indexed, so
        that search (8s+ measured) can only return unrelated chunks the
        relevance gate then rejects. A word within edit distance of a real
        indexed word is treated as a typo of it, never as an unknown Act.
        """
        match = _ACT_TITLE_ONLY_RE.match(query)
        if match is None:
            return False
        vocabulary = await self.vector_store.identity_vocabulary()
        if vocabulary is None:
            return False
        tokens = {
            token
            for token in re.findall(r"[a-z0-9]+", match.group("title").lower())
            if token not in _ACT_NAME_STOPWORDS and token != "ordinance"
        }
        missing = {token for token in tokens if token not in vocabulary}
        if not missing:
            return False
        return not any(
            difflib.get_close_matches(token, vocabulary, n=1, cutoff=0.8) for token in missing
        )

    async def _named_act_can_exist(self, act_name: str, known_variants: list[str] | None) -> bool:
        """False only when it is PROVEN that no indexed document can be the Act
        a citation named. A registered abbreviation (`known_variants`) always
        can exist. For any other name, `_chunk_matches_named_act` requires every
        distinctive word of the name to appear in the chunk's source filename or
        `act_name`; if one such word appears in NO document's filename or
        `act_name`, that match is impossible, and the unscoped act-agnostic
        search (whose every result would then be discarded) is pointless."""
        if known_variants:
            return True
        vocabulary = await self.vector_store.identity_vocabulary()
        if vocabulary is None:
            return True
        requested_tokens = {
            token
            for token in re.findall(r"[a-z0-9]+", act_name.lower())
            if token not in _ACT_NAME_STOPWORDS
        }
        return requested_tokens <= vocabulary

    async def retrieve(
        self,
        query: str,
        top_k: int = 8,
        filters: dict[str, Any] | None = None,
        intent: str | None = None,
        context_hint: str | None = None,
        matter_context: dict[str, Any] | None = None,
        mode: str = "hybrid",
        stage_timings: dict[str, float] | None = None,
    ) -> tuple[str, list[RetrievedChunk]]:
        """`matter_context` (from `app.rag.matter_context.MatterContext.as_filter()`)
        is the Jurisdiction Routing (Phase 2) applicability/version
        constraint -- `{"state_codes": [...], "locality": ..., "as_of_date": ...}`,
        or `None`/all-empty when the question is state-insensitive. Applied
        as a POST-filter over `results` right before this method returns
        (see `kb_jurisdiction.filter_by_matter_context`'s own docstring for
        why that single choke point, not a per-path change, is what makes
        this uniform across every internal retrieval path). `ChatService`
        additionally folds the SAME State constraint into its shared-branch
        Mongo `$or` (via `kb_jurisdiction.jurisdiction_or_branches`) so the
        DB-level candidate pool is narrowed too -- this post-filter is the
        backstop that holds even if a future retrieval path forgets to.
        """
        filters = dict(filters or {})
        state_codes = (matter_context or {}).get("state_codes") or []
        locality = (matter_context or {}).get("locality")
        as_of_date = (matter_context or {}).get("as_of_date")
        # Phase 1 "Jurisdiction-Aware Knowledge Base" (gap 1 fix): a chunk not
        # explicitly `review_status=approved` must never surface through
        # shared retrieval. Applied ONLY when the caller has no ownership
        # `$or` of its own (e.g. `SearchService`'s plain KB search) -- there,
        # every result is shared/unowned by construction, so a flat top-level
        # filter is correct and sufficient.
        #
        # When a caller DOES carry an ownership `$or` (`ChatService.
        # _prepare_rag_context`, Part 45/46), this must NOT be added here: a
        # top-level `review_status` key ANDs against every branch of that
        # `$or`, including a user's OWN private documents -- which never
        # carry a `review_status` field at all -- and would make a user's own
        # uploads invisible to themselves. That caller instead builds
        # `shared_retrieval_filters()` directly into its own shared/unowned
        # branch and leaves its private-ownership branches untouched; see its
        # own comments for the exact split.
        if "$or" not in filters:
            filters.setdefault("review_status", shared_retrieval_filters()["review_status"])
        named_section = _named_section_citation(query)
        known_variants: list[str] | None = None
        # The named-section regex handles full Act names. Short forms such
        # as "BNS 23", "Section 23 of BNS", and the accepted "secton"
        # typo are parsed by the intent detector instead; promote that
        # unambiguous pair into the same exact retrieval path.
        parsed_section = parse_section_lookup(query)
        parsed_act = parse_section_lookup_act(query)
        if (
            not named_section
            and parsed_section
            and parsed_act in _ACT_ABBREVIATION_TO_METADATA_NAMES
        ):
            known_variants = _ACT_ABBREVIATION_TO_METADATA_NAMES[parsed_act]
            named_section = (
                parsed_section,
                _ACT_ABBREVIATION_TO_CANONICAL_NAME.get(parsed_act, known_variants[0]),
            )
        article_match = _ARTICLE_CITATION_RE.search(query)
        # A constitutional TOPIC question ("preventive detention aur normal
        # arrest mein kya difference hai?", "illegal detention ke khilaf
        # habeas corpus petition kaun file kar sakta hai?") names no literal
        # "Article N" at all, so `article_match` alone would never route it
        # to the Constitution -- confirmed live (QA pass 2026-09-28), these
        # fell through to a full corpus-wide hybrid search and typically
        # landed on GLK or no-verified-context instead of the deterministic
        # Article this topic always means. Checked against the raw query
        # only (this runs before `rewritten` exists); every
        # `CONSTITUTION_TOPIC_ARTICLES` pattern is written to match the
        # Hindi/Hinglish/English phrasing directly for exactly this reason.
        constitution_topic_articles = next(
            (
                articles
                for pattern, articles in CONSTITUTION_TOPIC_ARTICLES
                if pattern.search(query)
            ),
            None,
        )
        if named_section:
            section_number, act_name = named_section
            short_act = re.sub(r"\s+", " ", act_name.upper().strip())
            if short_act in _ACT_ABBREVIATION_TO_METADATA_NAMES:
                known_variants = _ACT_ABBREVIATION_TO_METADATA_NAMES[short_act]
                act_name = _ACT_ABBREVIATION_TO_CANONICAL_NAME.get(short_act, known_variants[0])
                named_section = (section_number, act_name)
            filters.setdefault("section_number", section_number)
            # Security finding C6: chunk metadata stores `act_name`
            # inconsistently -- not just "Bharatiya Nyaya Sanhita" vs "The
            # Bharatiya Nyaya Sanhita", but real, confirmed-live corpus
            # variants like "Bhartiya Nyay Sanhita" and a garbled-ingest
            # "BHARA TIY A NY A Y A SANHITA" (see `_ACT_ABBREVIATION_TO_
            # METADATA_NAMES`'s own history below). The two-variant guess
            # this used to build matched NEITHER of those for BNS, so the
            # search below found nothing, fell through to the Act-agnostic
            # fallback a few lines down, and both BNS's and BNSS's Section
            # 302 chunks got the SAME unconditional floor at line ~407 --
            # this is the actual mechanism behind the live QA repro ("Section
            # 302 of the Bharatiya Nyaya Sanhita" answered from BNSS). When
            # this citation's Act resolves to one of the abbreviations that
            # list already tracks every known corpus spelling for, use that
            # full list; only fall back to the two-variant guess for an Act
            # this corpus has no tracked spellings for at all.
            known_variants = known_variants or _ACT_ABBREVIATION_TO_METADATA_NAMES.get(
                ACT_FULL_NAME_TO_ABBREVIATION.get(act_name.lower(), "")
            )
            filters.setdefault("act_name", known_variants or [act_name, f"The {act_name}"])
        elif article_match or constitution_topic_articles:
            # Article lookups have the same structural problem as short
            # section lookups: the operative text does not repeat the query's
            # topic words.  Constrain retrieval to the article recorded by the
            # chunker instead of asking similarity search to rediscover it.
            # The stored value only needs to be A valid Article number to
            # serve as the downstream "this is a Constitution question" gate
            # and cache-key material below -- the full needed-Article set
            # (possibly several, for a topic or a multi-Article comparison)
            # is resolved separately a few lines down.
            if article_match:
                article_number = article_match.group("number").upper()
            else:
                # The `elif` guarantees a non-empty topic tuple on this branch.
                assert constitution_topic_articles is not None
                article_number = constitution_topic_articles[0]
            filters.setdefault("article_number", article_number)
            filters.setdefault("instrument_type", "constitution")
        # Jurisdiction Routing (Phase 2), objective item 6: resolved State(s),
        # locality, and the as-of date are cache-key material, not just
        # filter material -- two callers asking byte-identical questions
        # under different matter contexts must never share a cached result
        # (`filters`'s own repr already differs when the $or embeds a
        # different State, but `as_of_date` lives OUTSIDE `filters` as a
        # post-filter input, so it needs to be named here explicitly too).
        # `mode` included: `mode="semantic"`/`"keyword"` run a genuinely
        # different single-leg search (see `MongoVectorStore.search`), so a
        # cached `mode="hybrid"` result for the same query/filters must never
        # be served back for a `mode="semantic"` call and vice versa.
        cache_key = (
            f"{query}:{filters}:{intent}:{sorted(state_codes)}:{locality}:{as_of_date}:{mode}"
        )
        if stage_timings is not None:
            stage_timings.setdefault("rewrite_ms", 0.0)
            stage_timings.setdefault("embedding_ms", 0.0)
            stage_timings.setdefault("vector_search_ms", 0.0)
            for _leg_key in RETRIEVAL_LEG_TIMING_KEYS:
                stage_timings.setdefault(_leg_key, 0.0)
        cache_payload = await retrieval_cache.get(cache_key, language=None)
        if cache_payload:
            metrics.increment("retrieval_cache_hit")
            return cache_payload["rewritten"], [
                RetrievedChunk(**item) for item in cache_payload["results"]
            ]
        metrics.increment("retrieval_cache_miss")
        rewrite_started = time.perf_counter()
        expanded_queries = self.query_rewriter.expand_queries(query, intent=intent)
        rewritten = self.query_rewriter.combine(expanded_queries)
        if stage_timings is not None:
            stage_timings["rewrite_ms"] = (time.perf_counter() - rewrite_started) * 1000
        concept_probe = f"{query} {rewritten}"
        # Prefer what the user literally asked. A rule's own rewrite may
        # mention a different mapped concept as supporting vocabulary (for
        # example criminal-intimidation expansion mentions "grievous hurt").
        # Re-scanning the combined rewrite from the first rule onward then
        # incorrectly selected ss.116/117 instead of s.351. Only use the
        # multilingual rewrite as a fallback when no raw-query rule matches.
        matched_concept_rule = next(
            (
                (act_key, section_numbers)
                for concept_pattern, act_key, section_numbers, _expansion in CONCEPT_SECTION_RULES
                if concept_pattern.search(query)
            ),
            None,
        ) or next(
            (
                (act_key, section_numbers)
                for concept_pattern, act_key, section_numbers, _expansion in CONCEPT_SECTION_RULES
                if concept_pattern.search(rewritten)
            ),
            None,
        )

        # A question that explicitly spans two Acts ("domestic violence act AND
        # divorce under the Hindu Marriage Act") matches one concept rule per
        # Act. Only the first used to be routed, and its fast path returned
        # before the other Act was ever looked up (2026-10-31: the answer cited
        # the DV Act alone, or the HMA alone). The raw query only, never the
        # rewrite, whose expansions mention neighbouring concepts on purpose.
        extra_concept_rules = _additional_concept_rules(query, matched_concept_rule)

        # Confirmed corpus gaps must never pay for a corpus-wide ANN/BM25
        # scan merely to reject its false positives later. The same narrow,
        # audited patterns power the answer's canonical coverage-gap note.
        if matches_total_absence_topic(query):
            return rewritten, []
        if not named_section and await self._is_unknown_act_only_query(query):
            metrics.increment("retrieval_skipped_unknown_act")
            if stage_timings is not None:
                stage_timings["retrieval_skipped_unknown_act"] = 1.0
            return rewritten, []

        async def _search_legs(search_filters: dict[str, Any]) -> list[RetrievedChunk]:
            # A citation pins `section_number`/`article_number` by equality, and
            # both search legs only return chunks satisfying their filters. If
            # not one retrievable chunk matches, the embedding and the
            # corpus-wide ANN/BM25 scan (10-14s measured for an impossible
            # section) can only return nothing -- so prove that first, cheaply
            # (indexed equality lookup), and skip them.
            if (
                "section_number" in search_filters or "article_number" in search_filters
            ) and not await self.vector_store.has_matching_chunks(search_filters):
                metrics.increment("retrieval_skipped_no_matching_chunks")
                if stage_timings is not None:
                    stage_timings["retrieval_skipped_unsatisfiable_filter"] = 1.0
                return []
            embedding_started = time.perf_counter()
            with Timer("embedding_latency_ms"):
                embeddings = await self.embeddings.embed_batch(expanded_queries)
            if stage_timings is not None:
                stage_timings["embedding_ms"] += (time.perf_counter() - embedding_started) * 1000
            search_started = time.perf_counter()
            leg_timings, leg_token = retrieval_timing.start()
            try:
                with Timer("retriever_latency_ms"):
                    # Each `vector_store.search()` call is an independent hybrid
                    # (embedding + BM25) lookup for one query VARIANT -- with
                    # nothing but `search_filters`/`top_k` shared between them,
                    # not a data dependency in sight. Previously awaited one at a
                    # time in a for-loop, so `expand_queries`' own point (asking
                    # the same question several ways to widen recall) directly
                    # multiplied this method's latency by however many variants
                    # it produced: confirmed live, a single chat turn logged 2-3
                    # separate `hybrid_retrieval_timing` events back to back,
                    # each ~5-8s, for one request. `reciprocal_rank_fusion` below
                    # sums each list's own per-document rank contribution and is
                    # insensitive to which order the lists arrive in, so running
                    # them concurrently changes only wall-clock time, not the
                    # merged result.
                    result_lists = list(
                        await asyncio.gather(
                            *(
                                self.vector_store.search(
                                    embedding, expanded_query, top_k, search_filters, mode=mode
                                )
                                for expanded_query, embedding in zip(
                                    expanded_queries, embeddings, strict=True
                                )
                            )
                        )
                    )
            finally:
                retrieval_timing.stop(leg_token)
            if stage_timings is not None:
                # `vector_search_ms` is the wall time of the whole dense+BM25
                # fan-out (see `app.rag.retrieval_timing`), kept as-is for
                # existing consumers; the per-leg fields below are additive.
                stage_timings["vector_search_ms"] += (time.perf_counter() - search_started) * 1000
                for _leg_key, _leg_ms in leg_timings.items():
                    stage_timings[_leg_key] = stage_timings.get(_leg_key, 0.0) + _leg_ms
            fused = reciprocal_rank_fusion(result_lists, k=settings.retrieval_rrf_k)
            fused = without_stub_chunks(fused)[:top_k]
            if stage_timings is not None:
                stage_timings["retrieval_total_ms"] += (
                    time.perf_counter() - embedding_started
                ) * 1000
            return fused

        # Exact citations do not need embeddings, ANN, BM25 or rank fusion.
        # The old order paid the full hybrid-search cost first (including a
        # 20-37s BM25 generation rebuild observed live) only to discard those
        # results once the source-verified heading lookup ran afterwards.
        # Take the deterministic path first and fall back to hybrid retrieval
        # only when legacy metadata/text genuinely cannot resolve it.
        results: list[RetrievedChunk] = []
        if named_section:
            section_number, act_name = named_section
            # Prefer the indexed metadata equality lookup.  Confirm the
            # provision number in the text before trusting it because a few
            # legacy overlap chunks carry the adjacent section's metadata.
            metadata_matches = await self.vector_store.find_by_section_number(
                section_number, filters
            )
            # Part 29 (2026-09-30): `(?:\d{1,2}\[)?` -- an OPTIONAL India-Code
            # amendment-insertion footnote marker before the number itself
            # ("2[143A. Power to direct interim compensation.--...", "1[66A.
            # Punishment for sending offensive messages..."). Confirmed live:
            # this exact bracket-prefixed shape is genuinely common corpus-wide
            # (2,704 approved chunks across ~150 documents carry a heading in
            # this form) -- without tolerating it, a chunk whose metadata
            # `section_number` is ALREADY correctly tagged (e.g. NI Act
            # 143A's own chunk, retagged by `scripts/kb_metadata_audit.py`)
            # still failed this confirmation step and fell through to the
            # noisier `find_named_section` fallback, which has the identical
            # gap (see that method's own matching comment) -- silently
            # defeating the fast, safe exact-citation path the retag was
            # supposed to restore. Still anchored to line-start (`^\s*`), the
            # actual safety property this check exists for: a real heading,
            # never a mid-sentence mention. Deliberately does NOT relax the
            # digit-count or add a closing `]` requirement -- the number
            # right after `[` must still be the EXACT requested section
            # number, so this can only ever make a confirmation more likely
            # to succeed for an already-metadata-correct chunk, never
            # introduce a new false confirmation.
            heading_pattern = re.compile(
                rf"(?m)^\s*(?:\d{{1,2}}\[)?{re.escape(section_number)}\.\s+"
            )
            heading_matches = [
                chunk for chunk in metadata_matches if heading_pattern.search(chunk.text)
            ]
            for chunk in heading_matches:
                chunk.metadata["section_number_provenance"] = "heading"
                chunk.metadata["section_number"] = section_number
                chunk.metadata["act_name"] = act_name
                chunk.metadata["source_type"] = "statute"
            if heading_matches and all(
                is_flagged_duplicate_source(chunk.metadata) for chunk in heading_matches
            ):
                # Every metadata-confirmed heading comes from a copy flagged as
                # a redundant duplicate. The Act's trusted document can still
                # hold the same provision under a stale/shifted section tag
                # (its heading sits mid-chunk), which the equality lookup above
                # cannot see; recover it with the text-heading scan rather than
                # answering only from the duplicate.
                trusted = _filter_to_named_act(
                    await self.vector_store.find_named_section(
                        section_number, act_name, filters, known_variants
                    ),
                    act_name,
                    known_variants,
                )
                known_ids = {chunk.chunk_id for chunk in heading_matches}
                heading_matches.extend(
                    chunk
                    for chunk in trusted
                    if chunk.chunk_id not in known_ids
                    and not is_flagged_duplicate_source(chunk.metadata)
                )
            heading_matches = prefer_trusted_sources(heading_matches)
            if not heading_matches:
                # Compatibility fallback for old indexes whose overlap
                # metadata points at the adjacent section.  This regex scan
                # is intentionally paid only when indexed equality failed.
                heading_matches = await self.vector_store.find_named_section(
                    section_number,
                    act_name,
                    filters,
                    known_variants,
                )
                # Task 3, "16 failures" regression (2026-09-29): the primary
                # fix is INSIDE `find_named_section` itself (passing
                # `known_variants` there closes the actual hole -- see that
                # method's own comment for the full "IT Act Section 43"
                # live repro). This second application of the same
                # allowlist is deliberate defense-in-depth, not redundant
                # dead weight: it also catches a wrong-Act chunk from any
                # OTHER implementation of `VectorStore.find_named_section`
                # that doesn't yet honour `known_variants` (the abstract
                # base's own compatibility stub, kept `None`-tolerant on
                # purpose), matching this codebase's existing layered
                # pattern (`_reject_confirmed_wrong_act` alongside `_chunk_
                # matches_named_act`).
                heading_matches = _filter_to_named_act(heading_matches, act_name, known_variants)
            if heading_matches:
                # A chunk can hold several provisions (older Gazette ingests
                # packed 481 and 482 into one chunk, tagged with the first
                # heading). The requested provision is the span from ITS heading
                # to the next one; handing the whole chunk on would let the
                # neighbouring provision leak into the answer. These are
                # in-memory copies -- nothing is written back to the index.
                for chunk in heading_matches:
                    if chunk.metadata.get("section_number_provenance") == "heading":
                        chunk.text = trim_to_section(chunk.text, section_number)
                # The named Act's own heading beats both similarity results
                # and stale section metadata from overlap chunks.
                results = heading_matches[:top_k]
        needed_articles: list[str] = []
        if "article_number" in filters:
            # Collect every Article this turn needs: every literal "Article
            # N" citation (a comparison like "Article 32 aur Article 226 ki
            # writ jurisdiction mein kya antar hai?" names TWO -- the old
            # single `article_match.group("number")` here only ever resolved
            # the first, silently dropping the second from a comparison) plus
            # any topic-only Article implied by `CONSTITUTION_TOPIC_ARTICLES`
            # ("preventive detention aur normal arrest mein kya difference
            # hai?" names no Article number at all but deterministically
            # means Article 22). Resolved the same source-identity-checked
            # way as `find_constitution_article` always has -- NOT through
            # `_ACT_ABBREVIATION_TO_METADATA_NAMES`, because the
            # Constitution's own `act_name` metadata is corrupted per-chunk
            # (confirmed live, QA pass 2026-09-28) and cannot be used as a
            # filter list the way every other Act above is.
            needed_articles = [match.upper() for match in _ARTICLE_CITATION_RE.findall(query)]
            if not needed_articles:
                needed_articles = [
                    number
                    for pattern, articles in CONSTITUTION_TOPIC_ARTICLES
                    if pattern.search(query) or pattern.search(rewritten)
                    for number in articles
                ]
            if needed_articles:
                merged: list[RetrievedChunk] = list(results)
                seen_ids = {chunk.chunk_id for chunk in merged}
                for article_number in dict.fromkeys(needed_articles):
                    for chunk in await self.vector_store.find_constitution_article(
                        article_number, filters
                    ):
                        if chunk.chunk_id in seen_ids:
                            continue
                        seen_ids.add(chunk.chunk_id)
                        chunk.score = max(chunk.score, _EXACT_SECTION_SCORE_FLOOR)
                        merged.append(chunk)
                if len(merged) > len(results):
                    results = merged[:top_k]
        # Common legal-topic questions already have a deterministic
        # Act/section map. Resolve those approved provisions directly before
        # paying for query embeddings plus several corpus-wide ANN/BM25
        # searches. Besides lowering latency, this prevents an unrelated
        # high-similarity chunk from forcing an unnecessary GLK fallback.
        if not results and matched_concept_rule:
            act_key, section_numbers = matched_concept_rule
            concept_results = await self._ensure_sections_present(
                [],
                filters,
                top_k,
                list(section_numbers),
                _ACT_ABBREVIATION_TO_METADATA_NAMES[act_key],
                canonical_act_name=_ACT_ABBREVIATION_TO_CANONICAL_NAME[act_key],
                exact_only=True,
            )
            concept_results = _keep_trusted_act_sources(concept_results, act_key)
            # A comparison rule is only a complete fast-path hit when every
            # requested provision was resolved. If even one legacy chunk has
            # shifted metadata and no heading match, retain the normal hybrid
            # fallback so its text can still be recovered and repaired by the
            # merge pass below.
            resolved_sections = {
                str(chunk.metadata.get("section_number") or "") for chunk in concept_results
            }
            # Multi-section topic maps deliberately include companion
            # punishment/exception provisions. Legacy overlap metadata can
            # leave one companion unresolved even when the two operative
            # provisions are already present. Two exact approved provisions
            # are sufficient to answer a comparison without a corpus-wide
            # search; with only one, retain the hybrid repair path (notably
            # needed for shifted s.304 in old snatching indexes).
            minimum_exact = 1 if len(section_numbers) == 1 else 2
            if len(resolved_sections.intersection(section_numbers)) >= minimum_exact:
                results = concept_results
                if extra_concept_rules:
                    extra_results = []
                    for extra_act, extra_sections in extra_concept_rules:
                        extra_found = await self._ensure_sections_present(
                            [],
                            filters,
                            top_k,
                            list(extra_sections),
                            _ACT_ABBREVIATION_TO_METADATA_NAMES[extra_act],
                            canonical_act_name=_ACT_ABBREVIATION_TO_CANONICAL_NAME[extra_act],
                            exact_only=True,
                        )
                        extra_results.append(_keep_trusted_act_sources(extra_found, extra_act))
                    results = _merge_multi_act_results(results, extra_results, top_k)
        if not results:
            results = await _search_legs(filters or {})
            # Part 28 continuation (wrong-source blocking): the exact,
            # Act-scoped lookup just above found nothing for this concept
            # rule's specific section(s) (a content gap, e.g. CPC's own
            # untagged Order XXXIX text), so this fell through to an
            # UNSCOPED, corpus-wide hybrid search -- which has no Act
            # awareness at all and can return a completely unrelated,
            # confirmed-different Act purely on similarity score (the actual
            # live failure mode: a Registration-Act question returning the
            # Motor Vehicles Act's own "registration" chunk, a CPC question
            # returning an unrelated approved Act). `matched_concept_rule`
            # already deterministically named which Act family this
            # question needs; a chunk confirmed to belong to a DIFFERENT,
            # already-audited Act is never a legitimate answer to it,
            # whatever its similarity score.
            if matched_concept_rule:
                act_key, _section_numbers = matched_concept_rule
                results = _reject_confirmed_wrong_act(results, act_key)
        # The Constitution PDF already present in some installations was
        # indexed before `article_number` metadata existed: its bare
        # "21. Protection of life..." headings were stored as
        # `section_number=21`.  Prefer the correct field for every new index,
        # but keep those existing indexes usable without a destructive
        # migration.  The fallback remains constrained to the exact number;
        # semantic ranking then selects the matching article text among any
        # same-numbered statutory sections.
        if article_match and "article_number" in filters:
            # Always prefer the Constitution itself over generic candidates.
            # Some bulk-ingested State Acts have ordinary sections
            # incorrectly tagged as constitutional articles; the previous
            # ``and not results`` guard let those false positives suppress
            # this source-identity-checked lookup entirely.
            #
            # A comparison question needs more than one Article (see
            # `needed_articles` above) -- checking every chunk against only
            # `article_match`'s single captured number would treat a
            # correctly-merged second Article's chunks as "generic
            # candidates" and wastefully re-fetch-and-collapse the result
            # back down to just the first Article, silently dropping the
            # rest of a comparison this block does not know was already
            # resolved.
            expected_articles = {number.upper() for number in needed_articles} or {
                article_match.group("number").upper()
            }
            constitution_results = (
                results
                if results
                and all(
                    str(chunk.metadata.get("article_number") or "").upper() in expected_articles
                    for chunk in results
                )
                else await self.vector_store.find_constitution_article(
                    article_match.group("number").upper(), filters
                )
            )
            if constitution_results:
                for chunk in constitution_results:
                    chunk.score = max(chunk.score, _EXACT_SECTION_SCORE_FLOOR)
                results = constitution_results[:top_k]
        # A named-Act citation ("Section 30 of the Information Technology
        # Act") sets an `act_name` filter above, but per-chunk `act_name`
        # extraction at ingest time is unreliable for documents that
        # reference OTHER Acts in their own text (confirmed live: the IT
        # Act's own chunks carry `act_name` values like "An Act"/"Copyright
        # Act"/"Indian Penal Code" -- whatever Act the chunk's surrounding
        # text happened to mention, not the document's own Act) -- an
        # `act_name` filter can zero out EVERY candidate on both legs even
        # though the actual section is sitting right there under a
        # differently-labeled chunk. Retrying without it (section_number
        # alone, which extraction gets right far more reliably) mirrors
        # `_apply_section_number_floor`'s own "never a hard failure over a
        # named-Act mismatch" fallback one function below -- this citation
        # path just never had the equivalent safety net until now.
        act_agnostic_fallback_used = False
        if (
            named_section
            and not results
            and "act_name" in filters
            and await self._named_act_can_exist(named_section[1], known_variants)
        ):
            act_agnostic_filters = {
                key: value for key, value in filters.items() if key != "act_name"
            }
            results = await _search_legs(act_agnostic_filters)
            act_agnostic_fallback_used = True
            # Part 46: dropping the `act_name` filter above trades "zero
            # candidates" for "an unscoped, corpus-wide similarity search",
            # which has no Act awareness at all -- live-reproduced, "Explain
            # Section 20 of BNS" landed here (the corpus's one real BNS
            # document was `needs_review`) and confidently returned the
            # Bombay Wild Animals and Wild Birds Protection Act's own,
            # completely unrelated, Section 20. `_filter_to_named_act` keeps
            # the IT-Act-mislabel rescue this fallback exists for (a chunk
            # whose OWN `act_name` field is wrong but whose source identity
            # still names the requested Act) while dropping a chunk that
            # is neither a known variant nor identity-matching -- see its
            # own docstring for why a denylist (`_reject_confirmed_wrong_
            # act`) is not enough here.
            named_act_name = named_section[1]
            results = _filter_to_named_act(results, named_act_name, known_variants)
        # Confirmed live (2026-09-16): "bhartiya nayay sanhita section 12"
        # (BNS has no Section 12 in this corpus at all) fell through to the
        # Act-agnostic fallback above, which returned 8 chunks from 8
        # completely different, genuinely unrelated Acts (Maharashtra
        # Devdasi Act, Bombay Smoke-Nuisances Act, a UP act, ...), each from
        # its own distinct source document -- then got floored to
        # `_EXACT_SECTION_SCORE_FLOOR` UNCONDITIONALLY, presented as
        # confident "sources" for a BNS question, and (since one was
        # UP-specific and the rest Maharashtra-specific) triggered a
        # spurious "Which State?" clarification on top. The comment above
        # this fallback describes the case it exists for -- the IT Act's
        # OWN chunks mislabeled with a wrong `act_name` like "Copyright
        # Act"/"Indian Penal Code" by unreliable per-chunk extraction --
        # which is a single real Act whose messy per-chunk act_name text
        # still overwhelmingly clusters around ONE source document. A
        # section number this thinly and diversely spread across many
        # distinct source documents is the opposite signal: the number is
        # simply common across many real, unrelated Acts, not a single
        # mislabeled one, so nothing here has actually been confirmed to
        # answer the cited Act at all. Flooring is skipped in that case --
        # results still fall through to the ordinary similarity-based
        # relevance gate downstream, same as any ungrounded query, rather
        # than being asserted as authoritative.
        _MAX_FALLBACK_SOURCE_DOCUMENTS = 2
        fallback_too_diverse = (
            act_agnostic_fallback_used
            and len({chunk.metadata.get("source_document") for chunk in results})
            > _MAX_FALLBACK_SOURCE_DOCUMENTS
        )
        # These concept regexes (`FIR_CONCEPT_RE`/`RAPE_CONCEPT_RE`/
        # `THEFT_CONCEPT_RE`) only match literal English/Hinglish trigger
        # words ("fir", "police complaint", "rape", "theft"...), so checking
        # only the raw `query` meant a native-script question about the exact
        # same concept never triggered the section-floor guarantee below --
        # confirmed live (qa-40q-multilingual-20260921 BUG-03): a Gurmukhi
        # "police complaint" question got the bare refusal while the
        # identical topic in Hinglish/English/Devanagari succeeded. `rewritten`
        # already carries `multilingual.py`'s English concept-bridge
        # expansion for any recognised native-language term (see
        # `legal_english_variants`), so checking it too catches those queries
        # without needing a native-script variant of each regex.
        if (named_section or article_match) and not fallback_too_diverse:
            if named_section and known_variants:
                # Security finding C6: even after the act-agnostic fallback
                # above, `results` can still hold a DIFFERENT Act's own
                # chunk for this same section number (that's the whole
                # reason the fallback exists) -- only a chunk whose OWN
                # `act_name` metadata actually matches the NAMED Act may
                # receive the "this is authoritative" floor. A different
                # Act's same-numbered chunk previously just kept its
                # ordinary, lower similarity score instead of tying with the
                # real answer -- but a same-numbered chunk from an
                # unregistered, unaudited Act (e.g. a State Act never listed
                # in `_ACT_ABBREVIATION_TO_METADATA_NAMES`) can still have a
                # perfectly ordinary, non-tied similarity score on its own
                # and survive the downstream relevance gate regardless of
                # flooring -- exactly the live-reproduced "Explain Section 20
                # of BNS" -> Bombay Wild Animals Act failure. Part 46: an
                # EXPLICITLY named Act must never present another Act's
                # provision as an answer at any score, so a confirmed-
                # non-matching chunk is dropped outright here too (not just
                # left unfloored), via the same allowlist check the
                # act-agnostic fallback above already applies. Every
                # surviving chunk earns the floor unconditionally rather than
                # re-checking literal `in known_variants` membership --
                # confirmed live, that stricter re-check silently missed a
                # chunk whose `act_name` this same code path (the heading-
                # match loop above) had just overwritten to the Act's
                # CANONICAL name (e.g. BNSS's canonical "BHARA TIY A NAGARIK
                # SURAKSHA SANHITA" is not itself a member of
                # `_ACT_ABBREVIATION_TO_METADATA_NAMES["BNSS"]`, which only
                # lists the "THE "-prefixed spelling) -- an exact, correctly-
                # found BNSS Section 36/187 heading match never received the
                # authoritative floor because of exactly this mismatch.
                # `_filter_to_named_act` already verified every surviving
                # chunk via `known_variants` OR identity tokens, so a second,
                # narrower gate here can only reintroduce the same class of
                # silent miss.
                named_act_name = named_section[1]
                results = _filter_to_named_act(results, named_act_name, known_variants)
                for chunk in results:
                    chunk.score = max(chunk.score, _EXACT_SECTION_SCORE_FLOOR)
            else:
                for chunk in results:
                    chunk.score = max(chunk.score, _EXACT_SECTION_SCORE_FLOOR)
        elif intent == "SECTION_LOOKUP":
            results = await self._apply_section_number_floor(
                query, results, filters, top_k, context_hint
            )
        elif FIR_CONCEPT_RE.search(concept_probe):
            results = await self._ensure_fir_section_present(results, filters, top_k)
        if RAPE_CONCEPT_RE.search(concept_probe):
            results = await self._ensure_sections_present(
                results,
                filters,
                top_k,
                list(RAPE_BNS_SECTION_NUMBERS),
                _ACT_ABBREVIATION_TO_METADATA_NAMES["BNS"],
            )
        # Apply the more specific concept map before broad topic injection.
        # For a snatching comparison, injecting every s.303 overlap chunk
        # first could push the lower-ranked (but exact) s.304 heading beyond
        # top_k before the concept rule had a chance to recognise it.
        # Part 46: this unconditional topic-concept injection previously ran
        # even when the query had ALREADY named an explicit, unambiguous
        # citation of its own -- live-reproduced, "Constitution Article 22
        # arrest rights" resolved Article 22 correctly (floored, exact) via
        # the article-lookup block above, then this block's own "arrest...
        # rights" `CONCEPT_SECTION_RULES` pattern (aimed at ordinary BNSS
        # arrest-procedure questions with no Article involved at all) matched
        # the SAME query's trailing "arrest rights" words and injected BNSS
        # Sections 35/38/47/48/57 into `results`, crowding the correct
        # Constitution Article 22 chunks out of `top_k` entirely. A topic
        # word match is inherently weaker evidence than a citation the user
        # actually typed (an Act+section pair or an "Article N"); a query
        # that already resolved one of those needs no topic-inferred guess on
        # top of it.
        if matched_concept_rule and not (named_section or article_match):
            act_key, section_numbers = matched_concept_rule
            results = await self._ensure_sections_present(
                results,
                filters,
                top_k,
                list(section_numbers),
                _ACT_ABBREVIATION_TO_METADATA_NAMES[act_key],
                canonical_act_name=_ACT_ABBREVIATION_TO_CANONICAL_NAME[act_key],
                exact_only=True,
            )
            for extra_act, extra_sections in extra_concept_rules:
                extra_found = await self._ensure_sections_present(
                    [],
                    filters,
                    top_k,
                    list(extra_sections),
                    _ACT_ABBREVIATION_TO_METADATA_NAMES[extra_act],
                    canonical_act_name=_ACT_ABBREVIATION_TO_CANONICAL_NAME[extra_act],
                    exact_only=True,
                )
                results = _merge_multi_act_results(
                    results, [_keep_trusted_act_sources(extra_found, extra_act)], top_k
                )
        if THEFT_CONCEPT_RE.search(concept_probe):
            results = await self._ensure_sections_present(
                results,
                filters,
                top_k,
                [THEFT_BNS_SECTION_NUMBER],
                _ACT_ABBREVIATION_TO_METADATA_NAMES["BNS"],
            )
        # Jurisdiction Routing (Phase 2): the single choke point every
        # internal path above (RRF fusion, named-section/article exact
        # lookup, the section-number floor fallback) funnels through before
        # this method returns -- see this function's own docstring and
        # `kb_jurisdiction.filter_by_matter_context`'s for why this is
        # deliberately here and not duplicated into each path above.
        commencement_act = None
        if matched_concept_rule and matched_concept_rule[1] == ("1",):
            commencement_act = matched_concept_rule[0]
        elif named_section and named_section[0] == "1":
            commencement_act = parsed_act or next(
                (
                    key
                    for key, name in _ACT_ABBREVIATION_TO_CANONICAL_NAME.items()
                    if name == named_section[1]
                ),
                None,
            )
        if commencement_act and _COMMENCEMENT_CUE_RE.search(query):
            results = await self._attach_commencement_notifications(
                results, commencement_act, filters, top_k
            )
        schedule_intent = parse_schedule_form_query(query)
        if schedule_intent is not None:
            results = await self._attach_schedule_form_chunks(
                results, schedule_intent, filters, top_k
            )
        for citation in _NOTIFICATION_CITATION_RE.finditer(query):
            cited = await self.vector_store.find_notification_by_citation(
                citation.group("prefix"), citation.group("number"), filters
            )
            results = self._with_leading_chunks(results, cited, top_k)
        # Explicit statute identity is binding: a question that names the BNS is
        # never answered from, or shown citations to, the BNSS (and vice versa).
        query_identity = extract_statute_identity(query)
        kept = [c for c in results if not foreign_statute_chunk(query_identity, c.metadata)]
        if len(kept) != len(results):
            metrics.increment("retrieval_foreign_statute_dropped", len(results) - len(kept))
            results = kept
        results = filter_by_matter_context(results, state_codes, locality, as_of_date)
        if settings.retrieval_debug:
            log.info(
                "expanded_retrieval_debug",
                query=query[:200],
                normalized_query=expanded_queries[0][:200] if expanded_queries else "",
                expanded_queries=expanded_queries,
                final_results=[
                    (chunk.chunk_id, round(chunk.score, 4), chunk.metadata.get("source_document"))
                    for chunk in results[:10]
                ],
            )
        await retrieval_cache.set(
            cache_key,
            {"rewritten": rewritten, "results": [result.model_dump() for result in results]},
            ttl_seconds=900,
        )
        return rewritten, results

    async def _attach_commencement_notifications(
        self,
        results: list[RetrievedChunk],
        act_key: str,
        filters: dict[str, Any],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Put the approved notification that appoints `act_key`'s commencement next to
        its Section 1. Found by metadata (a notification whose `parent_reference` names
        the Act's s.1(3)), never by similarity, and kept as a separate source: it is
        its own legal instrument, not part of the Act's Gazette."""
        names = [name for name, key in ACT_FULL_NAME_TO_ABBREVIATION.items() if key == act_key]
        if not names:
            return results
        notifications = await self.vector_store.find_commencement_notifications(names[0], filters)
        if not notifications:
            return results
        return self._with_leading_chunks(results, notifications, top_k)

    async def _attach_schedule_form_chunks(
        self,
        results: list[RetrievedChunk],
        intent: ScheduleFormIntent,
        filters: dict[str, Any],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Deterministic BNSS First Schedule / form routing (see
        `app.rag.schedule_forms`). The exact official chunks lead the result;
        an out-of-range form number ("BNSS Form 99" -- there are 58) returns
        nothing so the strict-RAG guard refuses instead of guessing."""
        if intent.kind == "invalid_form":
            metrics.increment("schedule_form_invalid_identifier")
            return []
        found = await self.vector_store.find_schedule_form_chunks(intent, filters)
        metrics.increment("schedule_form_route_hit" if found else "schedule_form_route_miss")
        if not found:
            return results
        # Only the exact matches: operative-section lookalikes would invite the
        # model to answer from prose when the table row is the authority.
        # Related context (e.g. the BNS section text) stays behind them.
        return self._with_leading_chunks(results, found, top_k)

    @staticmethod
    def _with_leading_chunks(
        results: list[RetrievedChunk], leading: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        """`leading` (exact metadata matches) first, floored like any exact citation, then
        the other results, without duplicates and never pushing a match past `top_k`."""
        if not leading:
            return results
        for chunk in leading:
            chunk.score = _EXACT_SECTION_SCORE_FLOOR
        leading_ids = {chunk.chunk_id for chunk in leading}
        others = [chunk for chunk in results if chunk.chunk_id not in leading_ids]
        return [*leading, *others][: max(top_k, len(leading))]

    async def _apply_section_number_floor(
        self,
        query: str,
        results: list[RetrievedChunk],
        filters: dict[str, Any],
        top_k: int,
        context_hint: str | None = None,
    ) -> list[RetrievedChunk]:
        """Phase 8 "Section-Number-Aware Retrieval": a bare "Section <N>" query
        (no Act named, so `_NAMED_SECTION_CITATION_RE` above doesn't apply) has
        two confirmed, independent failure modes that similarity ranking alone
        never recovers from:

        1. "Adjacent-section ranking" (e.g. "Section 302" -> Section 305):
           the reranker's lexical-overlap term rewards a chunk that mentions
           the query's tokens in ordinary prose ("...sub-section (1) of
           section 302...") over the section's OWN heading chunk, whose text
           starts "302." (number-plus-period, never matching the bare token
           "302" against `chunk.text.lower().split()`, which doesn't strip
           punctuation). Confirmed live: Section 302's own chunk scores
           overlap=0.5 against the query "Section 302"; the wrong-winning
           Section 305 chunk (which merely cross-references 302 mid-sentence)
           scores overlap=1.0 -- a 0.125-point swing at the reranker's 0.25
           weight, comfortably more than the ~0.001 raw-fusion-score gap
           between them. A second, independent contributor for some pairs
           (confirmed for Section 337 -> 338): the correct section's own text
           got chunked across an overlap boundary, so the specific chunk
           carrying its `section_number` doesn't start with the heading line
           at all and only earned "fallback" provenance (0.0 bonus) against
           the wrong-winner's "heading" provenance (0.05 bonus).
        2. "Low-number section recall" (Section 2, Section 5): the correct
           chunk doesn't merely lose the ranking -- it never enters the
           top-10 fused candidate pool on EITHER leg at all, confirmed live
           via a fresh per-leg trace. No amount of downstream reranking or
           flooring can rescue a chunk that was never retrieved.

        Both are the same underlying gap: nothing between retrieval and the
        LLM ever authoritatively checks "does this chunk's OWN metadata say
        it IS the requested section" -- everything upstream is similarity-
        or lexical-overlap-based, which a short, self-numbering citation
        query defeats structurally. `MongoVectorStore.find_by_section_number`
        is a direct metadata lookup, bypassing similarity scoring entirely,
        fixing (2); flooring any exact match to `_EXACT_SECTION_SCORE_FLOOR`
        (same constant, same magnitude already proven sufficient for the
        named-Act case) fixes (1). Scoped to chunk-level metadata equality,
        never to the whole candidate pool by query shape -- the exact mistake
        `_NAMED_SECTION_CITATION_RE`'s own history warns against (see its
        comment above), so a different Act's same-numbered section is
        floored too (still a genuine exact match, just not necessarily the
        Act the user meant -- an unresolved, separate ambiguity, not
        reintroduced here) rather than every merely-retrieved candidate.

        Re-truncates to `top_k` after merging -- a bare, multi-Act-ambiguous
        number (confirmed live: "Section 2" exact-matches 36 chunks across
        10 different Acts) would otherwise silently grow `results` past the
        caller's own candidate limit, which is exactly the "silently
        increase candidate limits" failure mode this phase was told to
        avoid. Since every exact match is floored well above any ordinary
        retrieval score, a plain re-sort-and-truncate keeps the exact
        matches (whichever `top_k` of them there are) and only drops the
        weakest NON-matching candidates -- it never drops an exact match in
        favor of one that isn't.

        Named-Act disambiguation (this addition): the "different Act, same
        number" ambiguity documented two paragraphs up was flagged but left
        unresolved by design -- until a query like "BNS 318" makes the Act
        explicit, at which point leaving it unresolved is a real, confirmed
        bug, not a documented gap. Live before this fix: "BNS 318" exact-
        matched BOTH BNS Section 318 ("Cheating") AND BNSS Section 318
        ("Record in High Court") and floored them to the IDENTICAL score
        (0.6175 == 0.6175 post-rerank) -- the final answer was only correct
        because the LLM happened to prefer the right chunk while generating
        text, not because retrieval ever picked one. When
        `parse_section_lookup_act` resolves a named Act to a corpus
        `act_name` this corpus actually has, `find_by_section_number` is
        scoped to that Act ALONE for this call -- the other Act's same-
        numbered chunk is simply never returned by it, so it never enters
        the floor loop below and keeps its low raw fused score instead of
        tying. Falls back to the unscoped, Act-agnostic lookup (identical to
        today's behavior) whenever no Act is named, or a named Act maps to
        nothing this corpus indexes -- never a hard failure, never a
        candidate-limit change of its own.

        Soft multi-Act tie-break (this addition): when the query names no
        Act at all (`act_abbreviation` is None) and the exact matches still
        span more than one distinct `act_name`, the prior behavior floored
        every one of them to the IDENTICAL `_EXACT_SECTION_SCORE_FLOOR`,
        leaving the choice among them to whatever the LLM happened to prefer
        while generating text -- not a retrieval decision at all.
        `_find_act_hint` checks the query text and a caller-supplied
        `context_hint` (recent conversation text) for a literal Act
        name/synonym and adds `_ACT_HINT_SCORE_BONUS` to matches from that
        Act only, never excluding the others. No hint found (the fully bare,
        no-context case) intentionally falls through to the exact prior
        flat-tie behavior, covered by
        `test_unnamed_act_bare_number_lookup_is_unchanged` -- there is no
        reliable signal to prefer one Act over another at that point, so
        this deliberately does not invent one (e.g. from raw fusion score,
        which is noise at this margin, not a real preference signal).
        """
        normalized_query = query.lower().strip()
        section_number = parse_section_lookup(normalized_query)
        if not section_number:
            return results
        act_abbreviation = parse_section_lookup_act(normalized_query)
        section_filters = filters
        if act_abbreviation:
            metadata_names = _ACT_ABBREVIATION_TO_METADATA_NAMES.get(act_abbreviation)
            if metadata_names:
                section_filters = {**filters, "act_name": metadata_names}
        exact_matches = await self.vector_store.find_by_section_number(
            section_number, section_filters
        )
        if not exact_matches and section_filters is not filters:
            # The named Act had no corpus match under any known naming
            # variant -- fall back to the Act-agnostic lookup rather than
            # silently returning nothing for a section that might still be
            # findable under a different Act.
            exact_matches = await self.vector_store.find_by_section_number(section_number, filters)
        if not exact_matches:
            return results
        act_hint = None
        distinct_acts = {match.metadata.get("act_name") for match in exact_matches}
        genuinely_ambiguous = not act_abbreviation and len(distinct_acts) > 1
        if genuinely_ambiguous:
            act_hint = _find_act_hint(query, context_hint)
        # Still ambiguous even after the soft hint above -- no code here can
        # safely guess, so the ONLY safe signal is telling the caller
        # (`ChatService._section_lookup_ambiguous_acts`) so it can ask the
        # user directly instead of silently answering for a possibly-wrong
        # Act. Tags every tied match's own metadata (rides through
        # reranking, which only ever touches `.score`) rather than changing
        # this function's return type -- `retrieve()` has three other call
        # sites (`search_service.py`, a standalone script, this file's own
        # tests) that would all need updating for a wider return tuple.
        ambiguous_act_names = (
            sorted(str(name) for name in distinct_acts if name)
            if genuinely_ambiguous and not act_hint
            else None
        )
        by_id = {chunk.chunk_id: chunk for chunk in results}
        hinted_chunk_ids: set[str] = set()
        for match in exact_matches:
            floor = _EXACT_SECTION_SCORE_FLOOR
            # `act_name` is not reliable on every chunk -- some documents
            # (confirmed live: the NI Act's own Section 138 chunk) carry a
            # mis-extracted `act_name` like "Notwithstanding anything
            # contained in the Code", a nearby sentence fragment rather than
            # the real Act name. `source_document` (the ingested filename)
            # is the one field this whole pipeline always sets correctly, so
            # it is checked as a second signal -- underscores/hyphens folded
            # to spaces so "Negotiable Instruments Act" matches
            # "Negotiable_Instruments_Act_1881_Complete_Act.pdf".
            act_name = (match.metadata.get("act_name") or "").lower()
            source_document = re.sub(
                r"[_\-.]", " ", match.metadata.get("source_document") or ""
            ).lower()
            # `act_hint and (...)`, wrapped in `bool()`, rather than
            # `bool(act_hint) and (...)` -- mypy narrows `act_hint` to `str`
            # inside the `and`'s right-hand side for the bare-variable form,
            # but not through an opaque `bool(act_hint)` call. Truthiness
            # (empty string treated the same as `None`) is unchanged either way.
            is_hinted = bool(
                act_hint and (act_hint.lower() in act_name or act_hint.lower() in source_document)
            )
            if is_hinted:
                floor += _ACT_HINT_SCORE_BONUS
                hinted_chunk_ids.add(match.chunk_id)
            existing = by_id.get(match.chunk_id)
            target = existing if existing is not None else match
            if ambiguous_act_names:
                target.metadata = {**target.metadata, "ambiguous_acts": ambiguous_act_names}
            if existing is not None:
                existing.score = max(existing.score, floor)
            else:
                match.score = floor
                results.append(match)
                by_id[match.chunk_id] = match
        # A hint bonus that only nudges `.score` cannot break a tie where
        # both candidates already sit at the reranker's own 1.0 ceiling
        # (confirmed live: NI Act and an unrelated Maharashtra Act's Section
        # 138 chunks both reached 1.0 before this floor ever applied, so
        # `max(existing.score, floor)` left them identical regardless of the
        # bonus). Sorting on the hint as an explicit secondary key breaks the
        # tie directly, independent of what the absolute scores turned out
        # to be.
        results.sort(
            key=lambda chunk: (chunk.score, chunk.chunk_id in hinted_chunk_ids), reverse=True
        )
        return results[:top_k]

    async def _ensure_fir_section_present(
        self, results: list[RetrievedChunk], filters: dict[str, Any], top_k: int
    ) -> list[RetrievedChunk]:
        """A FIR/Zero-FIR concept query ("FIR kya hota hai?", "FIR aur
        complaint mein kya farq hota hai?") carries no digits at all, so
        `_apply_section_number_floor`'s own `parse_section_lookup` never
        fires for it -- that path only activates for a literal "Section
        <N>"-shaped query. Confirmed live: even with the query rewriter's
        own "BNSS Section 173" text expansion (`FIR_CONCEPT_RE`'s docstring
        in `query_rewriter.py`), BNSS Section 173 -- the actual FIR-
        registration provision -- never enters the top-8 similarity-fused
        candidates, so the LLM's (correct) citation of "Section 173" then
        fails `answer_quality.evaluate`'s section-grounding check and the
        whole answer is discarded for the generic "no verified document"
        refusal. An exact metadata lookup, scoped to BNSS via the corrected
        `_ACT_ABBREVIATION_TO_METADATA_NAMES["BNSS"]` list above, sidesteps
        similarity ranking entirely -- mirroring `_apply_section_number_
        floor`'s own technique, just triggered by a known CONCEPT rather
        than a literal number in the query.
        """
        return await self._ensure_sections_present(
            results,
            filters,
            top_k,
            [FIR_BNSS_SECTION_NUMBER],
            _ACT_ABBREVIATION_TO_METADATA_NAMES["BNSS"],
        )

    async def _ensure_sections_present(
        self,
        results: list[RetrievedChunk],
        filters: dict[str, Any],
        top_k: int,
        section_numbers: list[str],
        act_names: list[str],
        *,
        canonical_act_name: str | None = None,
        exact_only: bool = False,
    ) -> list[RetrievedChunk]:
        """Shared merge step behind `_ensure_fir_section_present` and the
        BNS-offence companion-section check below: an exact metadata lookup
        for each of `section_numbers` (scoped to `act_names`), merged into
        `results` rather than replacing it -- an exact match already present
        keeps its slot with its score floored; a new one is inserted and the
        weakest non-matching candidate is the one that falls off `top_k`,
        exactly as `_apply_section_number_floor` already behaves for a
        literal citation.
        """
        section_filters = {**filters, "act_name": act_names}
        by_id = {chunk.chunk_id: chunk for chunk in results}
        for section_number in section_numbers:
            exact_matches = await self.vector_store.find_by_section_number(
                section_number, section_filters
            )
            # Reuse a semantically retrieved legacy chunk when its text has
            # the exact operative heading but overlap metadata points at the
            # neighbouring provision.  BNS s.304 is a real corpus example:
            # its text starts ``304. (1)`` while metadata says ``305``.
            heading_re = re.compile(
                rf"(?m)^[ \t]*{re.escape(section_number)}\.\s+(?:\(\d+\)|[^\n]{{0,180}}[—–])"
            )
            textual_matches = [
                chunk
                for chunk in results
                if chunk.metadata.get("act_name") in act_names and heading_re.search(chunk.text)
            ]
            for match in textual_matches:
                match.metadata["section_number"] = section_number
                match.metadata["section_number_provenance"] = "heading"
            exact_matches = textual_matches + [
                match
                for match in exact_matches
                if match.chunk_id not in {chunk.chunk_id for chunk in textual_matches}
            ]
            if canonical_act_name and not any(
                match.metadata.get("section_number_provenance") == "heading"
                for match in exact_matches
            ):
                # Several legacy PDF chunks carry the following provision's
                # number in metadata even though their text starts with this
                # provision (for example BNS s.304 stored as s.305).  The
                # source-identity-checked heading lookup repairs that without
                # requiring a destructive re-index.
                heading_matches = await self.vector_store.find_named_section(
                    section_number,
                    canonical_act_name,
                    filters,
                    act_names,
                )
                known_ids = {match.chunk_id for match in exact_matches}
                exact_matches.extend(
                    match for match in heading_matches if match.chunk_id not in known_ids
                )
            for match in exact_matches:
                existing = by_id.get(match.chunk_id)
                if existing is not None:
                    existing.score = max(existing.score, _EXACT_SECTION_SCORE_FLOOR)
                else:
                    match.score = _EXACT_SECTION_SCORE_FLOOR
                    results.append(match)
                    by_id[match.chunk_id] = match
        results.sort(key=lambda chunk: chunk.score, reverse=True)
        if exact_only:
            wanted = set(section_numbers)
            exact_results = [
                chunk
                for chunk in results
                if str(chunk.metadata.get("section_number") or "") in wanted
                and (
                    chunk.metadata.get("act_name") in act_names
                    or chunk.metadata.get("section_number_provenance") == "heading"
                )
            ]
            if exact_results:
                # Guarantee at least one chunk for every requested provision
                # before filling spare slots with continuations. Otherwise a
                # long early provision can occupy every top-k slot and make
                # the model's correct citation of a later companion section
                # fail the grounding gate.
                anchors: list[RetrievedChunk] = []
                anchor_ids: set[str] = set()
                for section_number in section_numbers:
                    candidates = [
                        chunk
                        for chunk in exact_results
                        if str(chunk.metadata.get("section_number") or "") == section_number
                    ]
                    if candidates:
                        preferred = max(
                            candidates,
                            key=lambda chunk: (
                                chunk.metadata.get("section_number_provenance") == "heading",
                                chunk.score,
                            ),
                        )
                        anchors.append(preferred)
                        anchor_ids.add(preferred.chunk_id)
                remainder = [chunk for chunk in exact_results if chunk.chunk_id not in anchor_ids]
                return (anchors + remainder)[:top_k]
        return results[:top_k]
