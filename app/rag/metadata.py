import re
from typing import Any

# A real section heading in Indian statute drafting is "<number>. <Title>.<dash><body>"
# on its own line, e.g. "173. Information in cognizable cases.—(1) Every information...".
# Anchoring to line-start and requiring the em/en-dash body separator within a short
# lookahead excludes two common false positives that a bare "Section N" search matches:
# footnote/amendment annotations ("1. Subs. by Act 10 of 2009, s. 38, for section 77
# (w.e.f. 27-10-2009).") and mid-sentence cross-references to a *different* act's section
# ("...fails to record any information given to him under sub-section (1) of section 173
# of the Bharatiya Nagarik Suraksha Sanhita...", found inside a Bharatiya Nyaya Sanhita
# chunk -- neither has a heading-style dash and both previously got misread as the
# chunk's own section number).
SECTION_HEADING_RE = re.compile(
    r"(?m)^[ \t]*(?:\d{1,2}\*?\[)?(\d{1,4}(?:-?[A-Z]{1,2})?)\.\s*[A-Z][^\n]{0,140}?[—–]"
)
# Some official sources (confirmed live: BNSS_2023_Official_Gazette.pdf's own
# text for section 173, the FIR-registration provision) print no title/dash
# at all before the operative text -- the line reads straight
# "173. (1) Every information relating to..." with the marginal title
# omitted from the extracted text entirely. SECTION_HEADING_RE structurally
# cannot match that (there is no dash within the lookahead), so every chunk
# of that document fell through to SECTION_LOOSE_RE below, which has no
# defence against cross-references -- confirmed live, 11 chunks whose real
# text was sections 173/181/223/397/etc. all got stamped "64" because a
# cross-reference to a DIFFERENT act's section 64 happened to be the first
# bare "section N" mention in the packed buffer. A section that opens
# directly on subsection (1) is exactly as structurally anchored as the
# title+dash form -- line-start, followed immediately by the literal "(1)"
# rather than by explanatory prose -- so it is trusted at the same
# "heading" provenance, not folded into the last-resort fallback.
SECTION_HEADING_NO_TITLE_RE = re.compile(
    r"(?m)^[ \t]*(?:\d{1,2}\*?\[)?(\d{1,4}(?:-?[A-Z]{1,2})?)\.\s*\(1\)"
)
# BNS review pass (Part 46): a THIRD real opening shape, structurally
# anchored exactly like the "(1)" case above -- no title, no dash, straight
# into a grammatically complete operative sentence -- but this ingestion-time
# extractor never recognised it at all (only `MongoVectorStore.
# find_named_section`'s own, narrower, RETRIEVAL-time regex did, as a
# compatibility fallback for chunks that already lack proper metadata -- it
# never fixes the metadata itself). Confirmed live: every one of BNS's own
# Sections 20-27, 29-36 and 38-42 opens this way ("20.Nothing is an offence
# which is done by a child under seven years of age.", "29.The exceptions in
# sections 25, 26 and 27 do not extend to...", "32.Except murder..."), and
# with no matching pattern here, `SectionAwareChunker._split_on_legal_
# boundaries` (which reuses this same closed vocabulary, see its own comment)
# never split on these lines either -- so these sections were silently merged
# into whichever chunk preceded them, `section_number` metadata went to
# whichever heading happened to be scanned first in that merged buffer, and
# these specific 21 provisions were both unsplit AND untagged.
#
# Closed, hand-checked vocabulary (same discipline as `_ACT_ABBREVIATION_TO_
# METADATA_NAMES` elsewhere in this app) rather than a generic "any capitalized
# word" catch-all, which would false-positive on a Table-of-Contents entry
# ("20. THE GOVERNOR") or a bracketed cross-reference. Kept in sync with
# `MongoVectorStore.find_named_section`'s own opener list (`app/rag/
# vector_store.py`) and `SectionAwareChunker._split_on_legal_boundaries`
# (`app/rag/chunker.py`) -- all three must recognise the same shapes, or a
# section can be correctly SPLIT but wrongly TAGGED (or vice versa).
#
# BSA review pass (Task 2, 2026-09-29): BSA (Bharatiya Sakshya Adhiniyam,
# 2023 -- `The_Bhara_Tiy_A_Sakshy_A_Adhiniy_Am_2023_6.pdf`) opens the large
# majority of its own sections this same title-less/dash-less way, but with
# evidence-act prose ("Facts which...", "The Court shall presume...", "No
# witness who...") rather than BNS's criminal-code idiom. Confirmed live: of
# 170 real section openers in the source PDF, 90 previously fell through to
# `SECTION_LOOSE_RE`, which does not anchor to the chunk's own leading
# number -- 4 of those 90 (sections 48/120/152/161) were consequently
# mistagged with an unrelated NUMBER MENTIONED INSIDE their own body text
# ("...under section 64...", "...referred to in section 151...") rather than
# their own true number, and the rest were silently merged into a
# neighbouring chunk. Each phrase below is a specific 2-3 word compound
# (never a single bare common word like "The"/"In"/"No"/"A" alone) chosen the
# same way the existing "No person"/"A consent"/"The right" entries were --
# hand-verified against this document's real text so the added surface area
# stays narrow. Sections still not covered after this (see
# `scripts/kb_repair_bsa_document.py`'s own coverage report) are a disclosed,
# not silently hidden, remaining gap.
SECTION_HEADING_GRAMMATICAL_OPENER_RE = re.compile(
    r"(?m)^[ \t]*(?:\d{1,2}\*?\[)?(\d{1,4}(?:-?[A-Z]{1,2})?)\.\s*(?:Nothing|Whoever|Every|When|Where|If|"
    r"No\s+person|Any\s+person|A\s+person|A\s+consent|The\s+right|Subject\s+to|"
    r"In\s+cases|The\s+exceptions|No\s+communication|Except|"
    r"A\s+confession|A\s+witness|Admissions\s+are|All\s+facts|All\s+persons|"
    r"An\s+accomplice|An\s+admission|An\s+attested|An\s+entry|Any\s+party|"
    r"Any\s+witness|Any\s+writing|Documents\s+shall|Entries\s+in|"
    r"Evidence\s+given|Evidence\s+may|Facts\s+necessary|Facts,?\s+not|"
    r"Facts\s+showing|Facts\s+which|In\s+a\s+prosecution|In\s+civil\s+cases|"
    r"In\s+criminal\s+proceedings|In\s+order\s+to|In\s+suits|"
    r"Judgments,?\s+orders|Judgments\s+or\s+orders|No\s+Judge|No\s+Magistrate|"
    r"No\s+acceptor|No\s+fact|No\s+one\s+shall|No\s+particular|No\s+public|"
    r"No\s+such|No\s+tenant|No\s+witness|Oral\s+admissions|Oral\s+evidence|Persons\s+who|"
    r"Primary\s+evidence|Secondary\s+evidence|Statements\s+made|"
    r"Statements\s+of|Statements,?\s+written|Such\s+certified|"
    r"The\s+Court\s+(?:shall|may)|The\s+Judge|The\s+admission|The\s+burden|"
    r"The\s+contents|The\s+credit|The\s+existence|The\s+fact\s+that|"
    r"The\s+improper|The\s+order|Whenever\s+any|Whenever\s+the|"
    r"Witnesses\s+to)\b"
)
# Handbook/commentary style sources cite sections as bracketed asides, e.g.
# "Changes with respect to FIR [Sec. 173 BNSS]" -- no heading line exists to anchor on,
# so this is the fallback for that document shape.
# A FOURTH real opening shape (Part 29, 2026-09-29): some older Gazette-style
# bare Acts (confirmed live: `IT_Act_2000_India_Code.pdf`'s own Chapter
# IX/XI/XIII -- ss.43, 65, 66, 67 and 50+ others) print a title that ends in
# an ordinary period, with the operative body starting on the NEXT line, and
# no em/en-dash anywhere ("43.  Penalty for damage to computer, computer
# system, etc.\nIf any person..."). `SECTION_HEADING_RE` cannot match (no
# dash within its lookahead) and `SECTION_HEADING_NO_TITLE_RE`/`_GRAMMATICAL_
# OPENER_RE` cannot either (a real title, not "(1)" or a body sentence,
# follows the number). Before this pattern, every one of this document's own
# sections fell through to whichever heading happened to be scanned first in
# a large merged buffer -- confirmed live: ss.43/66/67 (all independently
# requested, exact-citation questions) carried `section_number=None`.
#
# Deliberately requires the number+period to be followed by 2+ SPACES/TABS
# (not `\s`, which also matches a newline) -- this document's own title line
# consistently prints two spaces after the period, same-line. Confirmed live
# corpus-wide (2,642 files in `storage/knowledge_base`) that using bare `\s`
# instead false-positive-matched numbered FOOTNOTE lists whose number and
# text wrap onto separate physical lines ("2. \nIns. ibid." in
# EVIDENCE_ACT_1872_Official.pdf) as if they were section headings; requiring
# literal same-line spacing eliminated every one of those false positives
# while still matching the genuine heading (934 matches across 109 files,
# each hand-spot-checked, zero remaining false positives -- see this pattern's
# own test in `tests/test_section_number_metadata.py`). The title itself must
# contain no digit (`[^\n\d]`, non-greedy up to the first same-line period) --
# a genuine title never contains one, and this excludes a title that would
# otherwise swallow a following cross-reference number.
#
# Kept in sync with `SectionAwareChunker._split_on_legal_boundaries`
# (`app/rag/chunker.py`, its own lookahead form of this identical shape) --
# a section can otherwise be correctly SPLIT but wrongly TAGGED, or vice
# versa.
SECTION_HEADING_PERIOD_TITLE_RE = re.compile(
    r"(?m)^[ \t]*(?:\d{1,2}\*?\[)?(\d{1,4}(?:-?[A-Z]{1,2})?)\.[ \t]{2,}[A-Z][^\n\d]{0,140}?\.[ \t]*$"
)
# A sixth real opening shape (2026-10-12, confirmed live in
# Hindu_Marriage_Act_1955_India_Code.pdf): number, title, then a plain ASCII
# hyphen instead of the em/en dash `SECTION_HEADING_RE` requires --
# "13. Divorce - (1) Any marriage...", "2. Application of Act.- (1) ...",
# "13-A. Alternate Relief in Divorce Proceedings. - If any proceeding...".
# With no matching shape the whole Act fell back to paragraph splitting and
# each chunk was tagged from a cross-reference in its text ("...of Section 13,
# and..."), so the real grounds-for-divorce chunk had `section_number=None` and
# a chunk that merely mentioned Section 18 was tagged 18. As in the other
# shapes the title holds no digit (`[^\n\d]`), which excludes footnotes such as
# "5. Subs. by Act 3 of 1950 - ...". Kept in sync with the same shape in
# `SectionAwareChunker._split_on_legal_boundaries`.
# Title (no digits, may wrap once onto a lowercase-led line) up to a plain
# hyphen that is followed by the operative text, "(1)", or a line break.
SECTION_HEADING_ASCII_HYPHEN_BODY = (
    r"(?:[^\n\d]|\n[ \t]*(?=[a-z])){0,140}?"
    r"(?:(?:\.[ \t]*|[ \t])-[ \t]*(?:\(|[A-Z])|\.[ \t]*-[ \t]*\n|[a-z]-[ \t]*\n[ \t]*\n)"
)
SECTION_HEADING_ASCII_HYPHEN_RE = re.compile(
    r"(?m)^[ \t]*(?:\d{1,2}\*?\[)?(\d{1,4}(?:-?[A-Z]{1,2})?)\.[ \t]*[A-Z]"
    + SECTION_HEADING_ASCII_HYPHEN_BODY
)
# A line that OPENS with the word "Section"/"SECTION"/"Sec." and a number, then ends
# or continues with heading punctuation ("Section 35.", "SECTION 35 – Arrest...").
# Structural, unlike `SECTION_LOOSE_RE`, which matches the same words anywhere in
# running prose ("... under section 35 shall apply ...") and is therefore only ever a
# fallback, never a heading.
SECTION_HEADING_KEYWORD_RE = re.compile(
    r"(?m)^[ \t]*(?:Section|SECTION|Sec\.)[ \t]+(\d{1,4}(?:-?[A-Z]{1,2})?)(?![\dA-Za-z])[ \t]*(?:[.:—–-]|$)"
)
SECTION_BRACKET_RE = re.compile(r"\[\s*Sec\.?\s*(\d{1,4}[A-Z]{0,2})", re.IGNORECASE)
# Last-resort fallback: kept only for text that matches neither pattern above so
# metadata degrades to "less precise" rather than "absent". Previously
# `re.IGNORECASE` applied to the WHOLE pattern, which silently widened the captured
# group's `[0-9A-Z]` character class to match lowercase letters too -- so a mid-
# sentence phrase like "...under this Section shall be construed..." captured the
# literal word "shall" as a "section number" (same for "and"/"do"/"does"/"or").
# The trailing `[0-9A-Z()./-]*` was equally permissive, sweeping trailing
# punctuation into the stored value ("Section 147." -> "147.", "Section 356(2)"
# -> "356(2)"). Confirmed live: these exact junk values ("shall", "and", "147.",
# "356(2)", "141)", ...) were present in embeddings_metadata.section_number across
# BNS/BNSS/BSA. Fixed by (a) making only the "Section"/"Sec." keyword
# case-insensitive via an explicit [Ss] alternation instead of a pattern-wide flag,
# and (b) constraining the captured group to a real section identifier shape
# (1-4 digits, optional 1-2 letter suffix -- the same grammar SECTION_HEADING_RE
# and SECTION_BRACKET_RE already use), so "356(2)" still matches and correctly
# yields "356" (the subsection "(2)" stays in the body text, never in this field),
# while non-numeric words never match at all.
# BSA/BNS review pass (Task 2/4, 2026-09-29): (c) excludes a number immediately
# followed by "]" -- this is the Indian Gazette's own recurring PAGE-HEADER
# notation ("Sec. 1] THE GAZETTE OF INDIA EXTRAORDINARY <page>"), printed on
# EVERY page belonging to that Part/Section of the Gazette, not a genuine
# in-body cross-reference. Confirmed live: this is the opposite bracket
# position from `SECTION_BRACKET_RE`'s own handbook-citation shape
# ("[Sec. 173 BNSS]", bracket BEFORE "Sec") and is unrelated to it -- a
# genuine cross-reference is never immediately followed by "]". Without this
# exclusion, every page-header/divider line between two real sections
# silently inherited the header's OWN section number as if it were that
# stray page's actual content (confirmed: 22 orphaned continuation/
# illustration/Schedule chunks in `The_Bhara_Tiy_A_Sakshy_A_Adhiniy_Am_2023_
# 6.pdf` alone, all mis-stamped "1" because every page in this source happens
# to fall under "PART II, Section 1" of the Gazette itself, plus 3 more
# confirmed in the BNS bare-act source). These chunks now correctly get no
# `section_number` at all (honestly "unattributed", the same accepted state
# any chunk indexed before this field existed already has) rather than a
# wrong one -- an over-broad "carry forward the preceding chunk's own number"
# repair was deliberately NOT attempted here, since these chunks are
# continuations of whichever section preceded them across a page break and
# guessing that without re-verifying each one's real boundary would risk
# quietly reintroducing the exact page-boundary/text mismatch class of bug
# this whole review pass exists to fix.
SECTION_LOOSE_RE = re.compile(r"\b(?:[Ss]ection|[Ss]ec\.?)\s+(\d{1,4}[A-Z]{0,2})\b(?!\])")
# Case-SENSITIVE on purpose (2026-10-12): the Constitution's own title/running header
# is upper case, whereas an ordinary Act merely *mentions* "the Constitution of
# India" in prose. With IGNORECASE, BNS Section 197 (which does) was classified as
# the Constitution, so its heading was stored as `article_number=197` and a
# "Section 197 BNS" lookup could never find it.
CONSTITUTION_DOCUMENT_RE = re.compile(
    r"\bTHE\s+CONSTITUTION\s+OF\s+INDIA\b|भारत\s+का\s+संविधान",
)

# Which of the three patterns above actually produced `section_number` matters:
# a match from the section's own heading line is authoritative, a bracketed
# handbook-style citation ("[Sec. 173 BNSS]") is a cross-reference TO a
# section rather than that section's own text, and the loose last-resort
# pattern can match a bare mid-sentence mention ("...as provided under
# section 302...") inside a chunk that isn't about section 302 at all. Stored
# alongside `section_number` so retrieval/reranking can prefer a heading
# match over a cross-reference over a fallback match when several chunks
# claim the same section number (see `LegalReranker`'s
# `_SECTION_PROVENANCE_BONUS`). A chunk indexed before this field existed
# simply has no `section_number_provenance` key -- treated as lowest
# priority, same as `"fallback"`, everywhere this is read.
SECTION_NUMBER_PROVENANCE_HEADING = "heading"
SECTION_NUMBER_PROVENANCE_CROSS_REFERENCE = "cross_reference"
SECTION_NUMBER_PROVENANCE_FALLBACK = "fallback"
_SECTION_NUMBER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (SECTION_HEADING_RE, SECTION_NUMBER_PROVENANCE_HEADING),
    (SECTION_HEADING_NO_TITLE_RE, SECTION_NUMBER_PROVENANCE_HEADING),
    (SECTION_HEADING_GRAMMATICAL_OPENER_RE, SECTION_NUMBER_PROVENANCE_HEADING),
    (SECTION_HEADING_PERIOD_TITLE_RE, SECTION_NUMBER_PROVENANCE_HEADING),
    (SECTION_HEADING_ASCII_HYPHEN_RE, SECTION_NUMBER_PROVENANCE_HEADING),
    (SECTION_HEADING_KEYWORD_RE, SECTION_NUMBER_PROVENANCE_HEADING),
    (SECTION_BRACKET_RE, SECTION_NUMBER_PROVENANCE_CROSS_REFERENCE),
    (SECTION_LOOSE_RE, SECTION_NUMBER_PROVENANCE_FALLBACK),
)

# Document-shape signatures used to classify *source_type*, so retrieval can rank a
# statute's own text above commentary/case-law discussing the same provision. Checked
# against the document's own first ~5000 chars (the same window used for act_name),
# since the shape of a source -- judgment vs. FAQ vs. bare act -- is a document-wide
# property, not something that varies chunk to chunk.
# J\s+U\s+D\s+G... (one-or-more whitespace required between each letter) matches only
# the letter-spaced "J U D G M E N T" heading Indian judgments use on their own line --
# NOT the ordinary word "judgment", which turns up harmlessly in plain statute prose
# (e.g. a BNS table-of-contents entry like "judgment stating that it is doubtful of
# which offence..." or a BSA section title "Judgments of Courts when relevant"). Using
# \s* here previously matched the bare word and misclassified those two acts as case law.
CASE_LAW_RE = re.compile(
    r"IN THE (?:SUPREME COURT OF INDIA|HIGH COURT OF)|J\s+U\s+D\s+G\s+M\s+E\s+N\s+T|"
    r"CRIMINAL APPEAL NO|WRIT PETITION|SLP\s*\(|\bPetitioner\(s\)|\bRespondent\(s\)",
    re.IGNORECASE,
)
FAQ_RE = re.compile(r"\bFAQs?\b|Frequently Asked Questions", re.IGNORECASE)
# India Code PDFs' text layer sometimes has stray spaces inside words from font
# kerning ("A CT N O . 43 OF  1954" for "ACT NO. 43 OF 1954", "T he" for "The") --
# \s* between each letter of ACT/NO absorbs that without risking false positives,
# since the full "(ACT NO <digits> OF <year>)" sequence is specific enough on its own.
STATUTE_RE = re.compile(
    r"\(\s*A\s*C\s*T\s*N\s*O\s*\.?\s*\d+\s*OF\s*\d{4}\s*\)|BE it enacted by Parliament",
    re.IGNORECASE,
)
# A statute's own "definitions" clause -- e.g. '"cognizable offence" means...' -- is
# the single highest-priority source for a definition query, distinct from the rest
# of the same act's operative/procedural text. Checked per chunk, not per document,
# since only a small part of any given act is its Section 2 definitions clause.
DEFINITION_CLAUSE_RE = re.compile(r'"[^"\n]{2,60}"\s+(?:means|includes)\b')

SOURCE_TYPE_STATUTE = "statute"
SOURCE_TYPE_DEFINITION = "definition"
SOURCE_TYPE_CASE_LAW = "case_law"
SOURCE_TYPE_FAQ = "faq"
SOURCE_TYPE_COMMENTARY = "commentary"
# Phase 7 "TOC Contamination": every India-Code-style Act PDF prints a
# chapter/part index ("ARRANGEMENT OF SECTIONS" -> "SECTIONS" -> a run of
# bare "<N>. <Title>." lines) before the operative text actually starts.
# `SectionAwareChunker._split_on_legal_boundaries` correctly refuses to split
# on these bare entries (no heading-pattern dash), by design -- but that
# means the whole index block still ends up AS a chunk (via `_split_large`'s
# plain character-window slicing once it's too long for one chunk), with no
# distinguishing metadata of its own. Confirmed live: one such chunk's own
# cross-reference text ("...document described in section 337 or section
# 338...") still satisfies `SECTION_LOOSE_RE` below, stamping the ENTIRE
# multi-chapter index block with a single arbitrary `section_number` that
# then wins exact-match SECTION_LOOKUP acceptance over the real section's own
# heading-anchored chunk. A corpus-wide scan (looking for the literal
# "SECTIONS" header line every genuine index carries, not a generic
# many-numbered-lines heuristic -- that also matches legitimate
# footnote-heavy operative chunks) found 51 such chunks across 9 documents,
# 19 of them carrying a spurious `section_number`.
SOURCE_TYPE_INDEX = "index"


# `[A-Za-z ]+` (space, not \s) can't cross a newline -- PDF cover/TOC pages
# routinely wrap a multi-word act title one or two words per line ("The
# Bharatiya Nagarik\nSuraksha Sanhita"), so the un-collapsed search silently
# matches only the trailing line-fragment that happens to end in a suffix
# keyword ("Suraksha Sanhita"), dropping the rest -- confirmed baked into
# every chunk of Delhi_Police_Academy_FAQs_New_Criminal_Laws.pdf via
# `setdefault`. Matched against a whitespace-collapsed copy instead (`text`
# itself is left untouched -- SECTION_HEADING_RE depends on real line breaks).
# Requiring every word to be Title-Case and capping repetitions non-greedily
# (stop at the FIRST suffix keyword) keeps this from instead over-matching
# into surrounding prose once newlines no longer block it.
# Three compounding bugs beyond the generic-phrase one below, all confirmed
# live against real newly-ingested Acts: (1) the suffix keywords were
# matched case-SENSITIVELY ("Act", never "ACT"), so an all-caps gazette
# cover/title line -- exactly where a document's real name usually appears
# -- never matched the pattern at all; scoped inline `(?i:...)` fixes just
# the suffix without loosening the "must look like a capitalized phrase"
# check the rest of the pattern relies on to avoid matching ordinary prose.
# (2) requiring EVERY word (including connectors) to start with a capital
# letter meant an ordinary lowercase connector inside a real title ("Right
# TO Information Act" written in prose as "Right to Information Act") broke
# the run, truncating the capture to whatever came after the last connector
# ("Information Act") -- a small, closed set of the connectors Indian Act
# titles actually use is now allowed inside the repeated group without
# needing to start capitalized. (3) a per-word pattern of `[A-Z][A-Za-z]*`
# has no allowance for an internal hyphen, so a hyphenated official title
# ("Income-tax Act, 2025" -- confirmed the Act's OWN short-title clause
# spells it exactly this way, not "Income Tax") broke mid-word at the
# hyphen the same way a newline used to (see the un-collapsed-search comment
# above): matching from "Income" died needing `\s+` right where a literal
# "-" sat instead, so the whole attempt silently restarted past the hyphen
# and captured only the fragment after it ("TAX ACT"). `(?:-[A-Za-z]+)*`
# lets a word absorb any number of hyphenated segments as part of itself.
_ACT_NAME_CONNECTOR_WORDS = r"(?:to|of|and|for|the|in|on|by|from|at|with)"
_ACT_NAME_WORD = r"[A-Z][A-Za-z]*(?:-[A-Za-z]+)*"
ACT_NAME_RE = re.compile(
    rf"\b({_ACT_NAME_WORD}"
    rf"(?:\s+(?:{_ACT_NAME_WORD}|{_ACT_NAME_CONNECTOR_WORDS})){{0,6}}?"
    r"\s+(?:(?i:Act|Sanhita|Adhiniyam|Code)))\b"
)

# "Code of Civil/Criminal Procedure" (CPC/CrPC) structurally can never match
# ACT_NAME_RE above: that pattern requires the anchor keyword (Act/Sanhita/
# Adhiniyam/Code) to be the LAST word of the title, but these two Codes are
# named with "Code" FIRST -- "Code of Civil Procedure", not "Civil Procedure
# Code". Confirmed live: every chunk of CPC_1908_Official.pdf got `act_name`
# stamped "THE CODE" -- a bare-act self-reference ("...hereinafter referred
# to as the Code") that happened to be the first (and only) phrase in the
# document's own text that ends in the word "Code", since the real title
# never had a chance to match at all. Checked before the general pattern
# below since it's a precise, known-good shape rather than a heuristic guess.
_CODE_OF_PROCEDURE_RE = re.compile(
    r"\bCode\s+of\s+(Civil|Criminal)\s+Procedure(?:,?\s*(\d{4}))?", re.IGNORECASE
)

# Indian bare Acts print every amended provision with a footnote citing
# WHICH act inserted/substituted/omitted/repealed/renumbered it -- "1. Added
# by Act 2 of 1885, s. 4.", "Rep. by the Repealing and Amending Act, 1891
# (12 of 1891), s. 2 and Schedule I." -- and these footnotes are everywhere
# (one per amended/repealed section) in exactly the kind of operative-text
# chunk this function scans. `ACT_NAME_RE` cannot tell "the Act this
# footnote is CITING" from "the Act this document IS", so without a guard a
# chunk whose only "...Act"-shaped phrase is such a footnote gets `act_name`
# stamped with the wrong, unrelated amending Act's name -- confirmed live
# against real chunks of NEGOTIABLE_INSTRUMENTS_ACT_Official.pdf, in two
# different shapes:
#
# * The footnote's own verb IS the match's first captured word -- "1. Added
#   by Act 2 of 1885, s. 4." matches as "Added by Act" (Act/Sanhita/
#   Adhiniyam/Code is only required as the LAST word; nothing stops the
#   match starting mid-footnote). Caught by `_is_amendment_footnote_leader`
#   below, which checks the candidate's own first word.
# * The footnote's verb precedes the match, which starts at a REAL (but
#   unrelated) Act's name -- "Rep. by the Repealing and Amending Act, 1891"
#   matches as "Repealing and Amending Act" (itself a genuine, real Act --
#   `_is_generic_act_name` correctly does NOT reject it), with "Rep. by
#   the " sitting just before it. Caught by `_AMENDMENT_FOOTNOTE_CUE_RE`
#   against the ~40 characters immediately before the candidate match --
#   comfortably wider than "Ins. by the "/"Subs. by the " but short enough
#   to never reach back into the previous sentence's own text -- with an
#   optional trailing article since the cue and the cited Act's name are
#   almost never adjacent ("by the ___", "by an ___").
_AMENDMENT_FOOTNOTE_VERBS = r"ins(?:erted)?|subs(?:tituted)?|add(?:ed)?|om(?:itted)?|rep(?:ealed)?|amend(?:ed)?|re-?numbered"
_AMENDMENT_FOOTNOTE_LEADER_WORDS = frozenset(
    {
        "added",
        "ins",
        "inserted",
        "subs",
        "substituted",
        "omitted",
        "om",
        "repealed",
        "rep",
        "amended",
        "renumbered",
    }
)
_AMENDMENT_FOOTNOTE_CUE_RE = re.compile(
    rf"\b(?:{_AMENDMENT_FOOTNOTE_VERBS})\.?\s+by(?:\s+(?:the|an?))?\s*$",
    re.IGNORECASE,
)
_AMENDMENT_FOOTNOTE_LOOKBACK_CHARS = 40


def _is_amendment_footnote_leader(name: str) -> bool:
    first_word = name.split()[0].rstrip(".").lower()
    return first_word in _AMENDMENT_FOOTNOTE_LEADER_WORDS


# Non-greedy `{0,6}?` means `ACT_NAME_RE` always prefers the SHORTEST valid
# match -- and standard Indian legal drafting opens almost every Act's own
# preamble with the literal two-word phrase "An Act to [purpose]...", while
# the operative text is full of two-word backward-references like "under
# this Act"/"violates that Act". Both satisfy the pattern trivially (one
# capitalized filler word + the suffix keyword) and are shorter than any
# real title ("The Right to Information Act" = 5 words), so a plain
# `.search()` latches onto whichever generic phrase happens to appear
# first in the chunk instead of the document's actual name. Confirmed
# live: EVERY chunk of three separate newly-ingested Acts (RTI, CGST, IT
# Act) got `act_name` stamped "An Act" this way -- not a one-document
# fluke, a systemic mismatch between this regex's non-greedy preference and
# how Indian statutes are actually worded. `_is_generic_act_name` rejects
# exactly this shape (a single filler word, not a real multi-word title) so
# `extract()` below can keep searching the same chunk for a match that
# isn't one, rather than accepting the first (usually wrong) hit.
_GENERIC_ACT_NAME_LEADERS = {
    "an",
    "this",
    "that",
    "any",
    "such",
    "every",
    "no",
    "said",
    "which",
    "whose",
    "same",
    "aforesaid",
}


def _is_generic_act_name(name: str) -> bool:
    words = name[4:].split() if name.lower().startswith("the ") else name.split()
    core_words = words[:-1]  # drop the trailing Act/Sanhita/Adhiniyam/Code keyword itself
    if not core_words:
        # "The Act"/"The Code"/"The Sanhita"/"The Adhiniyam" alone -- exactly
        # as generic as "An Act" below, just reached by stripping a leading
        # "the " first, which left nothing between it and the suffix keyword
        # for the length-1 check to ever see. Confirmed live: this exact gap
        # is why a stray "...hereinafter referred to as the Code" self-
        # reference could pass as a real title for a document whose actual
        # name never matched (see `_CODE_OF_PROCEDURE_RE`'s docstring).
        return True
    return len(core_words) == 1 and core_words[0].lower() in _GENERIC_ACT_NAME_LEADERS


# The literal index-page fingerprint (see SOURCE_TYPE_INDEX above). PDF text
# extraction sometimes kerns the header apart ("SEC TIONS"), so the pattern
# tolerates optional whitespace mid-word rather than requiring it whole.
_TOC_HEADER_RE = re.compile(r"(?m)^\s*(?:ARRANGEMENT\s+OF\s+)?SEC\s*TIONS\s*$", re.IGNORECASE)
# A bare index entry: "<number>. <Title ending in a period>" alone on its own
# line, with no heading-pattern dash. Reuses the same number/title shape as
# `SECTION_HEADING_RE` minus the dash requirement, since that's exactly the
# one structural difference between a TOC entry and a real heading.
_TOC_LIST_LINE_RE = re.compile(r"(?m)^\d{1,4}[A-Z]{0,2}\.\s+[A-Z][^\n]{0,140}\.\s*$")
# Requires the header PLUS several list lines, not the header alone -- a
# chunk that merely trails off the tail end of a chapter's operative text
# into the next chapter's "SECTIONS" header (with few or no list lines
# actually captured in this chunk) shouldn't be swept in.
_TOC_MIN_LIST_LINES = 3


def is_toc_chunk(text: str) -> bool:
    if not _TOC_HEADER_RE.search(text):
        return False
    return len(_TOC_LIST_LINE_RE.findall(text)) >= _TOC_MIN_LIST_LINES


# `act_name` is the first Act-shaped phrase in a document's first 5000 characters, so
# an Act whose preamble or front matter cites another Act first is mislabelled
# (confirmed live 2026-10-12: the Evidence Act was "Code of Criminal Procedure,
# 1898", the Prevention of Corruption Act "Code of Criminal Procedure, 1973", RERA
# 2016 "Architects Act", the GI Act "Trade Marks Act", UAPA "Terrorist act", the
# Muslim Women Acts "Information Technology Act"/None). Act-scoped retrieval and the
# wrong-Act guards key on this field, so the titles below -- each read from the
# document's own first page -- are applied as an override, not a `setdefault`.
_ACT_NAME_OVERRIDES: dict[str, str] = {
    "EVIDENCE_ACT_1872_Official.pdf": "THE INDIAN EVIDENCE ACT",
    "PREVENTION_OF_CORRUPTION_1988_Official.pdf": "THE PREVENTION OF CORRUPTION ACT",
    "RERA_2016_Official.pdf": "THE REAL ESTATE (REGULATION AND DEVELOPMENT) ACT",
    "GI_ACT_1999_Official.pdf": (
        "THE GEOGRAPHICAL INDICATIONS OF GOODS (REGISTRATION AND PROTECTION) ACT"
    ),
    "FOREIGN_TRADE_DR_ACT_1992_Official.pdf": "THE FOREIGN TRADE (DEVELOPMENT AND REGULATION) ACT",
    "UAPA_1967_Official.pdf": "THE UNLAWFUL ACTIVITIES (PREVENTION) ACT",
    "MUSLIM_WOMEN_PROTECTION_RIGHTS_MARRIAGE_ACT_2019_Official.pdf": (
        "THE MUSLIM WOMEN (PROTECTION OF RIGHTS ON MARRIAGE) ACT"
    ),
    "MUSLIM_WOMEN_PROTECTION_RIGHTS_DIVORCE_ACT_1986_Official.pdf": (
        "THE MUSLIM WOMEN (PROTECTION OF RIGHTS ON DIVORCE) ACT"
    ),
    "MUSLIM_PERSONAL_LAW_SHARIAT_ACT_1937_Official.pdf": (
        "THE MUSLIM PERSONAL LAW (SHARIAT) APPLICATION ACT"
    ),
    "Model_Tenancy_Act_2021_MoHUA.pdf": "THE MODEL TENANCY ACT",
    # Not mislabelled -- pinned because a re-chunk re-derived the name ("THE NEGOTIABLE
    # INSTRUMENTS ACT" / none) and the retriever's Act registry matches these exact
    # spellings (`_ACT_ABBREVIATION_TO_METADATA_NAMES`).
    "Negotiable_Instruments_Act_1881_Complete_Act.pdf": "Negotiable Instruments Act",
    "The_Code_On_Social_Security_2020_2.pdf": "The Code on Social Security, 2020",
}


class MetadataExtractor:
    async def extract(self, text: str, base_metadata: dict[str, Any]) -> dict[str, Any]:
        metadata = dict(base_metadata)
        act_name_override = _ACT_NAME_OVERRIDES.get(str(metadata.get("source_document") or ""))
        if act_name_override:
            metadata["act_name"] = act_name_override
        if CONSTITUTION_DOCUMENT_RE.search(text):
            metadata["instrument_type"] = "constitution"
        toc = is_toc_chunk(text)
        collapsed = re.sub(r"\s+", " ", text)
        code_of_procedure_match = _CODE_OF_PROCEDURE_RE.search(collapsed)
        if code_of_procedure_match:
            kind, year = code_of_procedure_match.group(1), code_of_procedure_match.group(2)
            act_name: str | None = f"Code of {kind.title()} Procedure" + (
                f", {year}" if year else ""
            )
        else:
            act_match = next(
                (
                    m
                    for m in ACT_NAME_RE.finditer(collapsed)
                    if not _is_generic_act_name(m.group(1))
                    and not _is_amendment_footnote_leader(m.group(1))
                    and not _AMENDMENT_FOOTNOTE_CUE_RE.search(
                        collapsed[
                            max(0, m.start() - _AMENDMENT_FOOTNOTE_LOOKBACK_CHARS) : m.start()
                        ]
                    )
                ),
                None,
            )
            act_name = act_match.group(1).strip() if act_match else None
        # A chapter/part index chunk isn't "about" any single section -- it's
        # a listing OF many -- so it must never claim one via the same
        # heading/bracket/loose patterns real operative text uses (see
        # SOURCE_TYPE_INDEX above for the exact failure this prevents).
        section_result = None if toc else self._section_number(text)
        # The chunker's numbering-sequence split (`SectionAwareChunker.
        # _split_on_numbering_sequence`) knows this chunk opens section N even
        # when its heading has no title/dash/"(1)". That outranks a
        # cross-reference or fallback guess from the text, never a real heading.
        sequence_hint = metadata.pop("section_heading_hint", None)
        if (
            sequence_hint
            and not toc
            and (
                section_result is None
                or section_result[1]
                in {SECTION_NUMBER_PROVENANCE_CROSS_REFERENCE, SECTION_NUMBER_PROVENANCE_FALLBACK}
            )
        ):
            section_result = (str(sequence_hint), SECTION_NUMBER_PROVENANCE_HEADING)
        chapter_match = re.search(r"\bChapter\s+([IVXLCDM0-9A-Z -]+)", text, re.IGNORECASE)
        if act_name:
            metadata.setdefault("act_name", act_name)
        if section_result:
            section_number, provenance = section_result
            # The official Constitution uses the same bare "21. Title.—"
            # typography as Acts use for sections.  Once the document-level
            # signature has identified the instrument, record that heading as
            # an Article so an Article lookup cannot be mixed with Section 21
            # from unrelated Acts.
            provision_key = (
                "article_number"
                if metadata.get("instrument_type") == "constitution"
                else "section_number"
            )
            metadata.setdefault(provision_key, section_number)
            metadata.setdefault("section_number_provenance", provenance)
        if chapter_match:
            metadata.setdefault("chapter", chapter_match.group(1).strip())
        metadata.setdefault("source", metadata.get("source_document", "uploaded_document"))
        metadata.setdefault("legal_category", self._category(text))
        if toc:
            # Not a `setdefault` -- an index chunk's own shape always wins
            # here regardless of what the generic classifier below would
            # have guessed (it would say "statute", same as any real section,
            # since STATUTE_RE only looks at document-wide front matter).
            metadata["source_type"] = SOURCE_TYPE_INDEX
            metadata["is_toc"] = True
            return metadata
        metadata.setdefault("source_type", self._document_source_type(text))
        # Overrides the document-wide source_type only for the specific chunk that IS
        # the definitions clause -- everything else in a statute keeps "statute".
        if metadata.get("source_type") == SOURCE_TYPE_STATUTE and DEFINITION_CLAUSE_RE.search(text):
            metadata["source_type"] = SOURCE_TYPE_DEFINITION
        return metadata

    def _document_source_type(self, text: str) -> str:
        if CASE_LAW_RE.search(text):
            return SOURCE_TYPE_CASE_LAW
        if FAQ_RE.search(text[:1000]):
            return SOURCE_TYPE_FAQ
        if STATUTE_RE.search(text):
            return SOURCE_TYPE_STATUTE
        return SOURCE_TYPE_COMMENTARY

    def _section_number(self, text: str) -> tuple[str, str] | None:
        for pattern, provenance in _SECTION_NUMBER_PATTERNS:
            match = pattern.search(text)
            if match:
                return match.group(1).strip().replace("-", ""), provenance
        return None

    def _category(self, text: str) -> str:
        lowered = text.lower()
        if any(term in lowered for term in ["salary", "employment", "labour", "wages"]):
            return "Employment Law"
        if any(term in lowered for term in ["fir", "offence", "bail", "police"]):
            return "Criminal Law"
        if any(term in lowered for term in ["property", "deed", "tenant", "landlord"]):
            return "Property Law"
        if any(term in lowered for term in ["consumer", "refund", "defect"]):
            return "Consumer Law"
        return "General Law"
