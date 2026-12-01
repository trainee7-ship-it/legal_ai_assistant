"""Explicit, honest disclosure when the answer touches a legal topic whose
supporting primary authority is confirmed ABSENT from the approved Knowledge
Base -- as opposed to merely unretrieved.

Confirmed live (QA pass 2026-09-28), against the running Mongo corpus, not
assumed from the topic's plausibility:

* Zero chunks anywhere in the corpus (approved or otherwise) mention
  "Puttaswamy" -- the judgment that reads a right to privacy into Article 21
  is not KB-verified, even though Article 21's own text is.
* The Indian Succession Act is not genuinely present: the only chunks tagged
  `act_name="Indian Succession Act"` are mistagged chunks of an unrelated
  Odisha Stamp Act document (source-verified). Section 63 (the will-witness
  requirement) is not in the approved KB under any Act.
* The Hindu Succession Act, 1956 IS approved, but Sections 6, 8, 9 and 16 are
  not among its indexed text at all (confirmed by direct phrase search for
  each section's own marginal heading) -- a genuine content gap, not a
  metadata-shift problem like the ones `scripts/kb_metadata_audit.py` repairs.
* Adverse possession and the ancestral-vs-self-acquired-property distinction
  are judge-made doctrine; no case law is indexed for either.
* A writ against a private company is case-law dependent (Article 226 alone
  does not settle it); no such judgments are indexed.
* Transfer of Property Act Section 53A (part performance), Section 122 (gift,
  definition itself) and Section 106 (lease duration default) are not found
  under any tried `section_number` format in either approved TPA source
  document.

Two mechanisms, mirroring `app/rag/statute_currency.py`'s own split for the
same reason: a prompt-time directive is a request the model can still ignore
or phrase around, so `annotate_answer()` is the deterministic safety net that
runs after generation and can never be skipped. Extend only with a gap that
has been checked against the live corpus the same way -- a WRONG "this is
missing" note is nearly as bad as a wrong citation: it tells the user a real,
retrievable answer doesn't exist.
"""

from __future__ import annotations

import re

# Part 28 continuation (coverage-gap gate, 2026-09-28): the one fixed,
# canonical sentence every gap disclosure below must carry, prepended once by
# `annotate_answer` rather than baked into each individual note -- so ANY
# current or future `_GAP_RULES` entry is guaranteed to say this plainly,
# without needing six carefully-worded existing notes rewritten by hand to
# each restate it themselves.
CANONICAL_GAP_STATEMENT = (
    "Relevant verified provision is not currently present in the Knowledge Base."
)

# Part 28 continuation (2026-09-28): confirmed live -- for THIS specific,
# already-independently-verified-absent topic (and, deliberately, ONLY this
# one; see `TOTAL_ABSENCE_PATTERNS`'s own docstring for why every other
# `_GAP_RULES` entry is NOT included here), a question matching this pattern
# retrieved a chunk that scored well past the ordinary relevance floor
# purely on incidental vocabulary overlap ("identity theft" vs BNS Section
# 72's "identity of any person against whom an offence..."), producing a
# confident, machine_verified-labelled citation to a real but completely
# unrelated provision. `app.rag.relevance.is_relevant_chunk` uses this
# pattern to reject EVERY candidate chunk for a matching question,
# unconditionally, so the pipeline falls through to the honest no-verified-
# context/coverage-gap path instead of a wrong-source citation.
# "16 failures" regression, Task 4 (2026-09-29): Section 43 is deliberately
# NOT added to this hard-block pattern, even though the note below now says
# it is unverified too (see that note's own comment) -- `app.rag.retriever`'s
# principal-vs-amending-Act fix (Task 3) already makes a wrong "Section 43"
# match structurally impossible at the retrieval layer (the amendment Act's
# own clause 43 is hard-rejected there, not merely down-ranked), so a
# separate hard block here would be redundant, unlike 66/66C/66D/67 below,
# which are genuine content gaps no retrieval-layer identity fix can close.
#
# Part 29 (2026-09-29) update: bare Section 66 ("Hacking with computer
# system") is REMOVED from the trailing `66|67` alternation below -- confirmed
# live, `scripts/kb_metadata_audit.py`'s `_repair_it_act_untagged_sections`
# backfilled `section_number="66"` onto its own, real, already-approved
# chunk in the principal Act (`IT_Act_2000_India_Code.pdf`, page 20), which
# was previously simply untagged (not a mislabeled-Amendment-Act problem like
# 43 above). Hard-blocking it here now would incorrectly reject the correct
# answer this exact fix restored -- the same "a WRONG 'this is missing' note
# is nearly as bad as a wrong citation" principle this file's own docstring
# states. Section 67 stays blocked: its own chunk is also now correctly
# split and tagged (same fix pass, same document), but only in a STAGED
# candidate version (`document_status="staging"`) pending human approval via
# `scripts/kb_staged_version_review_cli.py` -- not yet retrievable, so this
# note is still factually accurate for 67 until that approval happens (at
# which point this pattern should drop "67" the same way "66" was dropped
# here). 66C/66D stay blocked unconditionally: confirmed genuinely absent
# from the principal Act's text corpus-wide (zero hits for "identity theft"/
# "cheating by personation"), not a metadata problem this fix pass could
# repair -- see `scripts/kb_metadata_audit.py`'s own
# `it_act_66c_66d_genuine_content_gap` finding.
# The former IT Act 66C/66D/67 absence rule was removed after reviewer
# ``satya`` approved both the consolidated India Code source and the staged
# Section 67 re-chunk on 2026-09-30.  Keeping that static rule would reject
# the exact approved chunks before retrieval.

CPC_SECTION_9_GAP_RE = re.compile(
    r"\bcivil\s+court.{0,30}\bjurisdiction\b|\bjurisdiction.{0,30}\bcivil\s+court\b|\bcpc\s+(?:section\s+)?9\b",
    re.IGNORECASE,
)
# 2026-09-29: `CPC_ORDER_39_GAP_RE` (and its `_GAP_RULES`/`TOTAL_ABSENCE_
# PATTERNS` entries) removed -- the premise it was built on ("present only in
# inadequately structured chunks, cannot be cited reliably") turned out to be
# incomplete on re-check. Order XXXIX Rule 1 -- the operative "grounds for a
# temporary injunction" text, the provision this topic's questions actually
# need -- is genuinely present, content-verified, and (as of
# `scripts/kb_metadata_audit.py`'s `_repair_cpc_order_39_rule_1_mistagged`)
# correctly tagged `section_number="Order XXXIX Rule 1"` and routed by a new
# `CONCEPT_SECTION_RULES` entry in `app/rag/query_rewriter.py`. Keeping this
# pattern registered would have hard-blocked retrieval for the exact question
# that new routing now answers correctly -- the same "a WRONG 'this is
# missing' note is nearly as bad as a wrong citation" principle this file's
# own docstring states, applied here by deleting the note once disproven
# rather than leaving it in place beside the fix that contradicts it.
HSA_COPARCENARY_GAP_RE = re.compile(
    r"\bcoparcenary\b|\bdaughter.{0,20}\b(?:equal\s+)?(?:rights?|share)\b.{0,20}\bcoparcen",
    re.IGNORECASE,
)
INDIAN_SUCCESSION_WILL_GAP_RE = re.compile(
    r"\b(?:will|vasiyat)\b[^.?!]{0,30}\bwitness(?:es)?\b|\bwitness(?:es)?\b[^.?!]{0,30}\b(?:will|vasiyat)\b",
    re.IGNORECASE,
)
# NI_ACT_INTERIM_COMPENSATION_GAP_RE: REMOVED (Part 29, 2026-09-29) -- see
# the removed `_GAP_RULES` entry's own comment, below, for the full
# evidence. Section 143A's real operative text was already indexed and
# approved, merely mistagged; this was a metadata problem, not a genuine
# content gap.

# Every `_GAP_RULES` pattern whose topic is confirmed TOTALLY absent from
# this corpus -- i.e. safe to unconditionally reject every retrieval
# candidate for, not merely annotate after the fact. Deliberately NOT every
# entry in `_GAP_RULES`: most of those describe a PARTIAL gap that is
# designed to coexist with a real, adjacent, retrievable answer (e.g. the
# Puttaswamy/privacy note is meant to accompany a genuine Article 21 answer;
# the Hindu-male-intestate note is meant to accompany a genuine Section 10
# answer) -- hard-rejecting retrieval for those would regress an
# already-working, confirmed-correct answer, not just block a wrong one.
# Extend this tuple only for a topic independently confirmed to have NO
# legitimate adjacent answer at all, the same evidentiary bar every other
# claim in this file is held to.
TOTAL_ABSENCE_PATTERNS: tuple[re.Pattern[str], ...] = (
    CPC_SECTION_9_GAP_RE,
    HSA_COPARCENARY_GAP_RE,
    INDIAN_SUCCESSION_WILL_GAP_RE,
)


def matches_total_absence_topic(question: str) -> bool:
    """Whether `question` touches a topic `TOTAL_ABSENCE_PATTERNS` has
    confirmed has no legitimate answer anywhere in this corpus -- used by
    `app.rag.relevance.is_relevant_chunk` to reject every retrieval
    candidate for it, regardless of similarity score."""
    return any(pattern.search(question or "") for pattern in TOTAL_ABSENCE_PATTERNS)


# (topic pattern, prompt directive, post-hoc disclosure note). The prompt
# directive is phrased as an instruction to the model; the post-hoc note is
# phrased as a statement to the reader appended verbatim.
_GAP_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        CPC_SECTION_9_GAP_RE,
        (
            f"{CANONICAL_GAP_STATEMENT} The indexed CPC sources do not currently contain a verified, "
            "retrievable copy of Section 9's operative text. Do not cite a similarly numbered form, footnote, "
            "or another Act as Section 9."
        ),
        "CPC Section 9's operative civil-jurisdiction text is not currently verified in this Knowledge Base.",
    ),
    (
        re.compile(r"\bright\s+to\s+privacy\b|\bputtaswamy\b", re.IGNORECASE),
        (
            "Privacy note: Article 21's own text guarantees only life and personal liberty by procedure "
            "established by law. It does not itself mention 'privacy'. The right to privacy was read into "
            "Article 21 by the Supreme Court in K.S. Puttaswamy v. Union of India (2017), which is NOT in this "
            "system's verified Knowledge Base. Answer what Article 21's text itself supports, and explicitly say "
            "that the judicial privacy doctrine is unverified general knowledge, not a Knowledge-Base-confirmed "
            "citation."
        ),
        (
            "Coverage note: Article 21's text does not itself mention privacy. The right to privacy was "
            "established by the Supreme Court's Puttaswamy judgment (2017), which is not currently in this "
            "system's verified Knowledge Base -- that specific judicial doctrine is general knowledge here, not "
            "a verified citation."
        ),
    ),
    (
        re.compile(r"\bwrit\b[^.?!]{0,40}\bprivate\s+compan", re.IGNORECASE),
        (
            "Case-law note: whether a writ lies against a private company depends on whether it performs a "
            "public function or is State-controlled -- settled only by case law, which is NOT in this system's "
            "verified Knowledge Base. State only the general Article 226/32 principle the Constitution text "
            "supports, and say plainly that the case-law test for a private company is unverified."
        ),
        (
            "Coverage note: whether a writ lies against a private company turns on case law (public-function/"
            "State-control tests) that is not currently in this system's verified Knowledge Base -- treat any "
            "answer on that specific point as unverified general knowledge, not a confirmed citation."
        ),
    ),
    (
        re.compile(
            r"\b(?:will|vasiyat)\b[^.?!]{0,30}\bwitness(?:es)?\b|\bwitness(?:es)?\b[^.?!]{0,30}\b(?:will|vasiyat)\b"
            r"|\bregistered\b.*\bunregistered\b.*\bwill\b|\bunregistered\b.*\bregistered\b.*\bwill\b"
            r"|\blegal.?heir\s+certificate\b|\bsuccession\s+certificate\b",
            re.IGNORECASE,
        ),
        (
            "Coverage note: the Indian Succession Act (the will-execution/witness Act, Section 63) is NOT "
            "genuinely present in this system's verified Knowledge Base -- the only chunks tagged with that "
            "Act's name are a confirmed mistagging of an unrelated Odisha Stamp Act document. Legal-heir and "
            "succession certificates are also largely state/administrative procedure. Do not present a witness "
            "count, a will-registration rule, or a uniform certificate procedure as Knowledge-Base-verified; "
            "state clearly that this needs independent verification or a qualified advocate."
        ),
        (
            "Coverage note: the Indian Succession Act (which governs will-execution/witness requirements) is "
            "not genuinely present in this system's verified Knowledge Base for this Act. Legal-heir/succession "
            "certificate procedure is also largely state-specific and administrative. Treat any specifics above "
            "as unverified general knowledge, not confirmed citations, and verify independently."
        ),
    ),
    (
        HSA_COPARCENARY_GAP_RE,
        (
            "Coverage note: Hindu Succession Act Section 6 (equal coparcenary rights for daughters, 2005 "
            "amendment) is NOT among the indexed text of this system's approved Hindu Succession Act source -- "
            "a genuine content gap, confirmed by direct search, not a retrieval failure. Do not cite Section 6 "
            "as if its text were verified here."
        ),
        (
            "Coverage note: Hindu Succession Act Section 6 (coparcenary/daughters' equal rights) is not among "
            "the indexed text of this system's approved source for that Act -- state this specifically rather "
            "than citing Section 6 as Knowledge-Base-verified."
        ),
    ),
    (
        re.compile(
            r"\bancestral\b.*\bself.?acquired\b|\bself.?acquired\b.*\bancestral\b", re.IGNORECASE
        ),
        (
            "Case-law note: the ancestral-vs-self-acquired-property distinction and a father's power to give "
            "self-acquired property to one child rest heavily on case law, which is NOT in this system's "
            "verified Knowledge Base. State only the statutory basics the KB supports, and flag the doctrinal "
            "parts as unverified."
        ),
        (
            "Coverage note: the ancestral-vs-self-acquired-property distinction rests heavily on case law not "
            "currently in this system's verified Knowledge Base -- treat the doctrinal specifics above as "
            "unverified general knowledge."
        ),
    ),
    (
        re.compile(r"\badverse\s+possession\b", re.IGNORECASE),
        (
            "Case-law note: adverse possession's conditions (nature, continuity, hostility, statutory period) "
            "are settled mainly by case law, which is NOT in this system's verified Knowledge Base. State only "
            "what the Limitation Act's own text supports, and flag the doctrinal elements as unverified."
        ),
        (
            "Coverage note: adverse possession is settled mainly by case law that is not currently in this "
            "system's verified Knowledge Base -- treat the doctrinal elements above as unverified general "
            "knowledge."
        ),
    ),
    (
        re.compile(
            r"\bpart\s+performance\b|\blease\b.*\bduration\b|\bgift\b.*\bdefinition\b|\bdefine[sd]?\s+gift\b",
            re.IGNORECASE,
        ),
        (
            "Coverage note: Transfer of Property Act Section 53A (part performance), Section 106 (lease "
            "duration default) and Section 122 (the definition of gift itself) were not found in either "
            "approved TPA source document under any tried section-number format. Do not cite these section "
            "numbers as Knowledge-Base-verified if they are not present in the retrieved context."
        ),
        (
            "Coverage note: TPA Section 53A (part performance), Section 106 (lease duration default) and "
            "Section 122 (gift's own definition) are not confirmed present in this system's approved Transfer "
            "of Property Act sources -- verify any claim about them independently."
        ),
    ),
    (
        re.compile(
            r"\bhindu\b[^.?!]{0,40}\bmale\b[^.?!]{0,20}\bintestate\b|\bmale\b[^.?!]{0,40}\bhindu\b[^.?!]{0,20}\bintestate\b"
            r"|\bhindu\b.*\bmale\b.*\b(?:without\s+will|bina\s+will)\b|\bhindu\b.*\bfemale\b.*\b(?:intestate|without\s+will|bina\s+will)\b",
            re.IGNORECASE,
        ),
        (
            "Coverage note: only Hindu Succession Act Sections 10 (and 15 for a female intestate) are "
            "confirmed present in the approved Knowledge Base. Sections 8 and 9 (the devolution-order "
            "provisions for a male Hindu) and Section 16 (the devolution order for a female Hindu) are NOT "
            "among the indexed text at all -- a genuine content gap, confirmed by direct search. Cite only "
            "Section 10/15 from verified context; explicitly name Sections 8/9/16 as not currently verified "
            "here rather than silently omitting or guessing at them."
        ),
        (
            "Coverage note: Hindu Succession Act Sections 8 and 9 (order of devolution for a male Hindu) and "
            "Section 16 (order of devolution for a female Hindu) are not among the indexed text of this "
            "system's approved source for that Act -- only Sections 10 and 15 are confirmed present. Treat any "
            "statement of the detailed heir order as unverified unless it is drawn from the retrieved Section "
            "10/15 text itself."
        ),
    ),
    # NI_ACT_INTERIM_COMPENSATION_GAP_RE / its _GAP_RULES entry: REMOVED
    # (Part 29, 2026-09-29) -- the premise ("Section 143A is not present
    # anywhere in the approved Knowledge Base") is disproven. Confirmed live:
    # the real, complete operative text was already indexed and approved in
    # `Negotiable_Instruments_Act_1881_Complete_Act.pdf`, just tagged
    # `section_number="shall"` (a garbled extraction artifact) instead of
    # "143A" -- `scripts/kb_metadata_audit.py`'s `_repair_ni_act_143a_
    # mistagged` retagged it. A metadata-tagging problem, not a content gap,
    # exactly the same class of mistake `CPC_ORDER_39_GAP_RE`'s own removal
    # note above describes. Keeping this pattern registered in
    # `TOTAL_ABSENCE_PATTERNS` would have hard-blocked retrieval for the
    # exact question this fix now answers correctly -- deleted rather than
    # left in place beside the fix that contradicts it, per this file's own
    # docstring principle.
    # NOT a gap rule (deliberately removed after being added and then
    # disproven within the same pass, 2026-09-28): this file originally
    # claimed no Minimum Wages Act, Payment of Wages Act, Payment of
    # Gratuity Act or Employees' Provident Funds Act content was indexed
    # under any name. That was wrong -- found live, minutes later, while
    # investigating an unrelated retrieval trace: `act_name="THE CODE"`, a
    # truncated extraction, was hiding 45 approved chunks of the real "Code
    # on Wages, 2019" (minimum wages + payment of wages, consolidated) and
    # 185 approved chunks of the real "Code on Social Security, 2020"
    # (Employees' Provident Fund + gratuity, consolidated) -- see
    # `scripts/kb_metadata_audit.py`'s `_repair_the_code_mislabel`, which
    # fixed both. Per this module's own docstring, "a WRONG 'this is
    # missing' note is nearly as bad as a wrong citation" -- so the note is
    # removed rather than left in place now that it is confirmed false, even
    # though this corpus's OWN section-number tagging inside those two
    # documents still shows the same overlap-chunk drift seen elsewhere
    # (not corrected this pass -- a general question may still sometimes
    # get an imprecise section number from hybrid search, but that is an
    # ordinary retrieval-relevance concern, not "nothing exists here at
    # all").
)


def coverage_gap_directive(question: str, context: str) -> str:
    """Prompt-time instructions for any topic in `_GAP_RULES` the question or
    retrieved context touches. Empty string when none apply, so the prompt
    stays unchanged for the overwhelming majority of turns."""
    combined = f"{question}\n{context}"
    directives = [directive for pattern, directive, _note in _GAP_RULES if pattern.search(combined)]
    if not directives:
        return ""
    return "\n\n".join(directives)


def annotate_answer(answer: str, question: str) -> str:
    """Deterministic post-hoc safety net: appends the matching gap note(s)
    when the QUESTION touches a known-absent authority, regardless of what
    the model actually said -- so a GLK fallback that never mentions the gap
    on its own still carries the disclosure.  Only ever ADDS a note; never
    rewrites or contradicts the answer itself.

    Always leads with `CANONICAL_GAP_STATEMENT` before the topic-specific
    note(s) -- the one fixed sentence every coverage-gap disclosure must
    carry, regardless of which specific `_GAP_RULES` entry fired, so a reader
    (or an automated check) never has to parse six differently-worded notes
    to confirm the same underlying fact was stated.
    """
    if not answer:
        return answer
    notes = [note for pattern, _directive, note in _GAP_RULES if pattern.search(question)]
    if not notes:
        return answer
    # Avoid appending the same note twice if a caller re-annotates (e.g. a
    # multi-turn edit of the same answer).
    new_notes = [note for note in dict.fromkeys(notes) if note not in answer]
    if not new_notes:
        return answer
    parts = (
        new_notes if CANONICAL_GAP_STATEMENT in answer else [CANONICAL_GAP_STATEMENT, *new_notes]
    )
    return f"{answer}\n\n" + "\n\n".join(parts)
