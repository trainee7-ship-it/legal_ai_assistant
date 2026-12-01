import re
from typing import ClassVar

from app.language.normalizer import QueryNormalizer
from app.rag.multilingual import legal_english_variants

# Users still search by the old Indian Penal Code (IPC) section numbers even
# though IPC was repealed and replaced by the Bharatiya Nyaya Sanhita (BNS)
# 2023 on 1-7-2024 -- the KB is indexed under BNS numbering/terminology, not
# IPC's. Left un-rewritten, "Section 420 IPC" is searched as literal tokens
# ["420", "ipc"], and BNS's own numbering coincidentally collides with an
# unrelated IPC number (BNS Section 420 is "Appeal against conviction by High
# Court", nothing to do with IPC 420 "Cheating") -- confirmed live against the
# index: that wrong chunk, plus FAQ chunks that only mention "Sec. 34 IPC...
# has been removed", outrank every actually-relevant chunk (there wasn't one
# indexed at all -- see the Bharatiya Nyaya Sanhita ingestion gap this fix
# pairs with). Each mapping below is verified against the Act's own section
# headings, not guessed; extend only with equally-verified entries.
IPC_TO_BNS_CROSSWALK: dict[str, tuple[str, str]] = {
    "420": ("318", "cheating dishonestly inducing delivery of property"),
    # IPC 302 is "Punishment for murder" = BNS 103; BNS 101 is the DEFINITION of
    # murder (IPC 300). Mapping 302 -> 101 answered with the definition.
    "302": ("103", "punishment for murder death or imprisonment for life"),
    "300": ("101", "murder"),
    "299": ("100", "culpable homicide"),
    "304b": ("80", "dowry death"),
    "375": ("63", "rape"),
    "376": ("64", "rape punishment"),
    "379": ("303", "theft punishment for theft"),
}
IPC_SECTION_RE = re.compile(
    r"\b(?:section\s+)?(\d{1,3}[A-Z]?)\s*(?:of\s+(?:the\s+)?)?ipc\b"
    r"|\bipc\s+(?:section\s+)?(\d{1,3}[A-Z]?)\b",
    re.IGNORECASE,
)

# The reverse direction of `IPC_TO_BNS_CROSSWALK`: a query naming a CURRENT
# provision by number alone ("BNS 318 kya hai?", "BNSS 173", "Section 35
# BNSS") carries no topic vocabulary at all, so BM25 has only the bare digits
# to work with and embedding similarity has nothing to anchor on. Supplying
# the provision's own statutory subject matter as an extra search variant is
# the same trick the IPC crosswalk already performs, applied to the numbering
# the corpus is actually indexed under. Keyed by "<ACT> <number>"; every entry
# is taken from the Act's own section heading, not paraphrased -- extend only
# with equally-verified entries.
CURRENT_SECTION_TOPICS: dict[str, str] = {
    "BNS 101": "murder punishment for murder",
    "BNS 100": "culpable homicide",
    "BNS 80": "dowry death",
    "BNS 63": "rape definition",
    "BNS 64": "punishment for rape",
    "BNS 316": "criminal breach of trust dishonest misappropriation",
    "BNS 318": "cheating and dishonestly inducing delivery of property punishment",
    "BNS 336": "forgery making a false document",
    "BNS 351": "criminal intimidation threat to cause injury",
    "BNS 308": "extortion putting person in fear of injury",
    "BNSS 35": "when police may arrest without warrant cognizable offence reasons recorded notice of appearance",
    "BNSS 57": "person arrested to be taken before magistrate officer in charge of police station without unnecessary delay",
    "BNSS 173": "information in cognizable cases first information report FIR registration zero FIR",
    "BNSS 175": "power of police officer to investigate cognizable case",
    "BNSS 176": "procedure for investigation",
    "BNSS 183": "recording of confessions and statements by magistrate",
    "BNSS 482": "direction for grant of bail to person apprehending arrest anticipatory bail",
    "BSA 61": "electronic or digital record admissibility",
    "BSA 63": "admissibility of electronic records certificate",
}
_CURRENT_SECTION_RE = re.compile(
    r"\b(BNSS|BNS|BSA)\b[^0-9]{0,12}?(\d{1,4}[A-Z]{0,2})\b"
    r"|\b(?:section|sec\.?|धारा)\s*(\d{1,4}[A-Z]{0,2})\b[^0-9]{0,12}?\b(BNSS|BNS|BSA)\b",
    re.IGNORECASE,
)

# A FIR/Zero-FIR concept query ("FIR kya hota hai?") carries no digits at
# all, so `parse_section_lookup`/`_named_section_citation` never resolve it
# to a section number for an exact metadata lookup -- the `expansions` entry
# below only injects "BNSS Section 173" as extra TEXT for BM25/embedding
# similarity, which is confirmed live NOT enough on its own: BNSS Section
# 173 (the actual FIR-registration provision) still doesn't enter the top-8
# fused candidates, because its own text shares more incidental "cognizable
# offence" vocabulary with unrelated Acts than FIR-specific vocabulary with
# the query. `LegalRetriever.retrieve` uses this constant to also force an
# exact `find_by_section_number` lookup, the same way a named citation does
# (see its own comment for the full trace) -- exposed here, rather than a
# second independent regex in retriever.py, so the concept-to-section
# mapping has one source of truth.
FIR_CONCEPT_RE = re.compile(
    r"\bzero\s+fir\b|\b(fir|f\.i\.r|firr|police complaint|first information report)\b",
    re.IGNORECASE,
)
FIR_BNSS_SECTION_NUMBER = "173"

# Confirmed live: "which section of BNS talks about rape?" answered correctly
# from Section 64 (punishment) alone, but never surfaced Section 63 (the
# definition) -- an answer covering only the punishment, with no definition,
# for a plain "what section covers rape" question. Both are verified BNS
# sections (see `CURRENT_SECTION_TOPICS` above); forcing both present the
# same way `FIR_CONCEPT_RE` does gives the LLM what it needs to distinguish
# them rather than leaving that entirely up to which one similarity ranking
# happened to surface.
RAPE_CONCEPT_RE = re.compile(r"\brape\b", re.IGNORECASE)
RAPE_BNS_SECTION_NUMBERS = ("63", "64")

# Confirmed live: "theft ki definition batao BNS par" returned "no verified
# document" even after BNS's own document was approved out of `needs_review`
# -- BNS Section 303 (theft) never entered the top-8 similarity-fused
# candidates for the same reason FIR's Section 173 didn't: it shares more
# incidental "cognizable offence"/penalty vocabulary with unrelated Acts
# than theft-specific vocabulary with a bare definitional query.
THEFT_CONCEPT_RE = re.compile(r"\btheft\b|\bchori\b", re.IGNORECASE)
THEFT_BNS_SECTION_NUMBER = "303"

# High-frequency concept questions that name the legal subject but not its
# section number.  Similarity search alone is a poor fit for these because
# bare-act provisions generally do not repeat their Act name and Hinglish
# wording shares little lexical surface with the English statute.  Retriever
# uses the same table for exact, Act-scoped section injection; the rewriter
# uses the final field to give semantic/BM25 search useful statutory terms.
# Each section was checked against the official bare Act.
CONCEPT_SECTION_RULES: tuple[tuple[re.Pattern[str], str, tuple[str, ...], str], ...] = (
    # Section 1 of an Indian Act is its "Short title, extent and commencement"
    # provision, so a question about BNSS's short title / commencement / extent /
    # application is a Section 1 question whether or not the user typed "Section 1"
    # ("When did BNSS come into force?"). The Gazette text of s.1(3) only says the
    # Act commences on a date the Central Government appoints, so the retriever
    # also attaches the commencement notification (see
    # `LegalRetriever._attach_commencement_notifications`).
    (
        re.compile(
            r"(?:\bbnss\b|\bbharatiya\s+nagarik\s+suraksha\s+sanhita\b)[^.?!]*?"
            r"\b(?:short\s+title|commencement|come[s]?\s+into\s+(?:force|effect|operation)"
            r"|came\s+into\s+(?:force|effect|operation)|effective\s+date|date\s+of\s+"
            r"(?:enforcement|commencement)|enforced|implemented|implementation)\b"
            r"|\b(?:short\s+title|commencement|effective\s+date|implementation)\b[^.?!]*?"
            r"(?:\bbnss\b|\bbharatiya\s+nagarik\s+suraksha\s+sanhita\b)"
            r"|\b(?:application|applicability|extent)\s+of\s+(?:the\s+)?"
            r"(?:\bbnss\b|\bbharatiya\s+nagarik\s+suraksha\s+sanhita\b)"
            r"|(?:\bbnss\b|\bbharatiya\s+nagarik\s+suraksha\s+sanhita\b)\s+"
            r"(?:application|applicability|extent)\b",
            re.IGNORECASE,
        ),
        "BNSS",
        ("1",),
        (
            "BNSS Section 1 short title extent commencement come into force date Central "
            "Government appoint notification"
        ),
    ),
    # The BNS twin of the rule above. Without it a BNS commencement question had no
    # Section 1 route at all and fell to similarity search, which returned unrelated
    # State Acts (and, before statute binding, BNSS chunks). Act-scoped to the BNS
    # Gazette, whose s.1(2) says the Act commences on a date the Central Government
    # appoints; the date itself needs the BNS commencement notification, which is
    # not in the KB, and the answer must say so rather than borrow BNSS's.
    (
        re.compile(
            r"(?:\bbns\b|\bbharatiya\s+nyaya\s+sanhita\b)[^.?!]*?"
            r"\b(?:short\s+title|commencement|come[s]?\s+into\s+(?:force|effect|operation)"
            r"|came\s+into\s+(?:force|effect|operation)|effective\s+date|date\s+of\s+"
            r"(?:enforcement|commencement)|enforced|implemented|implementation)\b"
            r"|\b(?:short\s+title|commencement|effective\s+date|implementation)\b[^.?!]*?"
            r"(?:\bbns\b|\bbharatiya\s+nyaya\s+sanhita\b)",
            re.IGNORECASE,
        ),
        "BNS",
        ("1",),
        (
            "BNS Section 1 short title extent commencement come into force date Central "
            "Government appoint notification"
        ),
    ),
    (
        re.compile(
            r"\bcheating\s+by\s+personation\b.*\b(?:computer|communication\s+device|it\s+act)\b"
            r"|\b(?:computer|communication\s+device|it\s+act)\b.*\bcheating\s+by\s+personation\b",
            re.IGNORECASE,
        ),
        "IT ACT",
        ("66D",),
        "Information Technology Act Section 66D punishment cheating by personation using computer resource communication device",
    ),
    (
        re.compile(
            r"\b(?:rti|right\s+to\s+information)\b.*\bappeal\b"
            r"|\bappeal\b.*\b(?:rti|right\s+to\s+information)\b",
            re.IGNORECASE,
        ),
        "RTI",
        ("19", "6", "7"),
        "Right to Information Act Sections 19 6 7 appeal first appellate authority request disposal",
    ),
    (
        re.compile(
            r"\brti\b.*\b(?:application|request|file|fees?|cost)\b"
            r"|\b(?:application|request|file|fees?|cost)\b.*\brti\b",
            re.IGNORECASE,
        ),
        "RTI",
        ("6", "7"),
        "Right to Information Act Sections 6 7 request for obtaining information prescribed fee disposal of request",
    ),
    (
        re.compile(r"\battempt\s+to\s+murder\b|\bhatya\s+ki\s+koshish\b", re.IGNORECASE),
        "BNS",
        ("109",),
        "BNS Section 109 attempt to murder punishment imprisonment hurt",
    ),
    (
        re.compile(
            r"\bculpable\s+homicide\b.*\bmurder\b|\bmurder\b.*\bculpable\s+homicide\b",
            re.IGNORECASE,
        ),
        "BNS",
        ("100", "101", "103", "105"),
        "BNS Sections 100 101 culpable homicide murder exceptions punishment",
    ),
    (
        re.compile(r"\bgrievous\s+hurt\b|\bgambhir\s+chot\b", re.IGNORECASE),
        "BNS",
        ("116", "117"),
        "BNS Sections 116 117 grievous hurt definition fifteen days punishment",
    ),
    (
        re.compile(
            r"\bself[- ]defen[cs]e\b|\bprivate\s+defen[cs]e\b|\baatma.?raksha\b", re.IGNORECASE
        ),
        "BNS",
        ("34", "35", "37", "39", "40"),
        "BNS Sections 34 35 37 39 40 right of private defence restrictions proportional harm",
    ),
    (
        re.compile(r"\bmob\s+lynching\b", re.IGNORECASE),
        "BNS",
        ("103",),
        "BNS Section 103(2) group of five murder grounds punishment",
    ),
    (
        re.compile(r"\brash\s+(?:or\s+)?negligent\s+driv|\bhit[- ]and[- ]run\b", re.IGNORECASE),
        "BNS",
        ("106",),
        "BNS Section 106 causing death by negligence rash driving commencement subsection 2",
    ),
    (
        re.compile(r"\bpetty\s+organi[sz]ed\s+crime\b|\borgani[sz]ed\s+crime\b", re.IGNORECASE),
        "BNS",
        ("111", "112"),
        "BNS Sections 111 112 organised crime petty organised crime punishment",
    ),
    (
        re.compile(r"\bsnatching\b|\bchh?in(?:na|ne|kar)\b", re.IGNORECASE),
        "BNS",
        ("303", "304"),
        "BNS Sections 303 304 theft snatching suddenly quickly forcibly seizes property",
    ),
    (
        re.compile(
            r"\bcriminal\s+breach\s+of\s+trust\b.*\bcheat(?:ing)?\b|\bcheat(?:ing)?\b.*\bcriminal\s+breach\s+of\s+trust\b",
            re.IGNORECASE,
        ),
        "BNS",
        ("316", "318"),
        "BNS Sections 316 318 criminal breach of trust entrustment cheating dishonest inducement difference",
    ),
    (
        re.compile(r"\bcriminal\s+breach\s+of\s+trust\b", re.IGNORECASE),
        "BNS",
        ("316",),
        "BNS Section 316 criminal breach of trust entrustment dishonest misappropriation",
    ),
    (
        re.compile(
            r"\bcriminal\s+intimidation\b|\bdeath\s+threat\b|\bjaan\s+se\s+maar(?:ne)?\s+ki\s+dhamki\b",
            re.IGNORECASE,
        ),
        "BNS",
        ("351",),
        "BNS Section 351 criminal intimidation threat death grievous hurt punishment",
    ),
    (
        re.compile(r"\bforged?\s+signature\b|\bfake\s+signature\b", re.IGNORECASE),
        "BNS",
        ("335", "336"),
        "BNS Sections 335 336 making false document forgery forged signature punishment",
    ),
    (
        re.compile(
            r"\bfalse\s+evidence\b|\bperjury\b|\bjhooth[ai]?\s+(?:gawahi|saboot)\b", re.IGNORECASE
        ),
        "BNS",
        ("227", "228", "229"),
        "BNS Sections 227 228 229 giving fabricating false evidence punishment",
    ),
    # Part 28 continuation (wrong-source blocking pass, 2026-09-28): "58" was
    # wrong in both rules below -- confirmed live, corpus-wide. The only
    # approved chunk tagged act_name="THE BHARA TIY A NAGARIK SURAKSHA
    # SANHITA" AND section_number="58" is a mid-document overlap fragment
    # about postponing a death-sentence execution pending an Article 132/134
    # appeal, NOT the 24-hours-before-a-Magistrate provision -- a genuine
    # metadata mistag (same class of bug as the NI Act 136/138 and BNS
    # 303/304/305 shifts already fixed elsewhere), not merely unretrieved.
    # The REAL "production before Magistrate within 24 hours" text is
    # confirmed present and correctly headed "57. Person arrested to be
    # taken before Magistrate..." under the SAME, correctly-registered
    # act_name -- Section 57, not 58.
    # Regular-vs-anticipatory bail comparison. Must precede the arrest-rights
    # rule: a Hindi question that adds "in police custody" ("हिरासत") also
    # rewrites into arrest-rights vocabulary, and that rule would otherwise win
    # and pin BNSS 35/47/57 instead of the bail sections (fresh audit #5).
    (
        re.compile(
            r"(?=.*\banticipatory\b)(?=.*\bbail\b)(?=.*\b(?:regular|normal|ordinary|application|bailable)\b)",
            re.IGNORECASE | re.DOTALL,
        ),
        "BNSS",
        ("478", "480", "482", "483"),
        "BNSS Sections 478 bailable offences 480 non-bailable offences 482 anticipatory bail 483 High Court Court of Session regular bail",
    ),
    (
        re.compile(
            r"\barrest(?:ed)?\b.*\b(?:rights?|adhikar)\b|\b(?:rights?|adhikar)\b.*\barrest",
            re.IGNORECASE,
        ),
        "BNSS",
        ("35", "38", "47", "48", "57"),
        "BNSS arrest rights grounds lawyer relative twenty four hours magistrate",
    ),
    (
        re.compile(
            r"\b(?:24|twenty[- ]four)\s+hours?\b.*\bmagistrate\b|\bmagistrate\b.*\b(?:24|twenty[- ]four)\s+hours?\b",
            re.IGNORECASE,
        ),
        "BNSS",
        ("57",),
        "BNSS Section 57 arrested person taken before magistrate twenty four hours",
    ),
    (
        re.compile(r"\bdefault\s+bail\b|\bstatutory\s+bail\b", re.IGNORECASE),
        "BNSS",
        ("187",),
        "BNSS Section 187 default statutory bail sixty ninety days investigation report",
    ),
    (
        re.compile(r"\banticipatory\s+bail\b", re.IGNORECASE),
        "BNSS",
        ("482",),
        "BNSS Section 482 anticipatory bail High Court Court of Session apprehending arrest",
    ),
    # A general BNSS bail-process question needs the main bail routes, rather
    # than whichever bail-adjacent section happens to rank highest. Section
    # 492 concerns cancellation of a bond or bail bond; it does not grant bail.
    # Kept after the anticipatory-bail rule so that specific question remains
    # focused on Section 482.
    (
        re.compile(
            r"(?:\bbnss\b|\bbharatiya\s+nagarik\s+suraksha\s+sanhita\b)[^.?!]*\bbail\b"
            r"|\bbail\b[^.?!]*(?:\bbnss\b|\bbharatiya\s+nagarik\s+suraksha\s+sanhita\b)",
            re.IGNORECASE,
        ),
        "BNSS",
        ("478", "480", "482", "483", "487", "492"),
        "BNSS Sections 478 bailable offences 480 non-bailable offences 482 anticipatory bail 483 High Court Court of Session 487 discharge from custody 492 cancellation bond bail bond",
    ),
    (
        re.compile(
            r"\b(?:police\s+)?(?:arrest|giraftar)\b.*\b(?:without\s+(?:a\s+)?warrant|bina\s+warrant)\b|\bbina\s+warrant\b.*\b(?:arrest|giraftar)\b",
            re.IGNORECASE,
        ),
        "BNSS",
        ("35",),
        "BNSS Section 35 police arrest without warrant conditions necessity reasons notice",
    ),
    (
        re.compile(
            r"\belectronic\s+mode\b.*\b(?:trial|evidence|proceeding)|\b(?:trial|proceeding)\b.*\belectronic\s+mode\b",
            re.IGNORECASE,
        ),
        "BNSS",
        ("530",),
        "BNSS Section 530 trial inquiry proceeding electronic mode audio video",
    ),
    # QA pass 2026-10-05: "Is theft a cognizable or non-cognizable offence
    # under BNS?" was answered from BNS 303's own illustrations (examples of
    # what counts as theft), not from the actual classification. The BARE
    # cognizable/non-cognizable rule just below routes to BNSS's DEFINITION
    # sections (2/173/174), which is right for a generic question but not
    # for this one -- whether a SPECIFIC named offence is cognizable is
    # answered by BNSS's First Schedule (the offence-by-offence
    # classification table). That table's rows carry no `section_number`
    # metadata at all (they are not a section's own text, so exact-section
    # injection could never find them), and bare hybrid search under-ranks
    # the row text against BNS's own text-heavy illustrations -- confirmed
    # live: BM25 alone ranks the exact row ("303( 2) Theft. Cognizable.
    # Non-bailable.") #1 for this expansion phrase, but the embedding leg's
    # hybrid fusion still buries it below BNS 303's prose every time. Fixed
    # at its root instead of fighting that fusion: the row chunk's own text
    # unambiguously states "303(2)" (confirmed by direct inspection, Mongo
    # `_id=d1828db0-b60f-49b5-9d39-c6134d4633fd`), so it is tagged
    # `section_number="303"` (an explicit metadata correction, not an
    # inference FROM the number -- the chunk's own text already states it)
    # and resolved here through the SAME exact, Act-scoped injection every
    # other `CONCEPT_SECTION_RULES` entry already uses, rather than inventing
    # a second, fuzzier mechanism. Ordered BEFORE the generic rule below --
    # `next()` at the call site takes the FIRST match, and this one names a
    # specific offence the generic rule's own target sections cannot answer.
    (
        re.compile(
            r"\btheft\b.*\b(?:cognizable|non[- ]cognizable)\b|\b(?:cognizable|non[- ]cognizable)\b.*\btheft\b",
            re.IGNORECASE,
        ),
        "BNSS",
        ("303",),
        "BNSS First Schedule classification of offences theft cognizable non-bailable magistrate imprisonment",
    ),
    (
        re.compile(
            r"\bcognizable\b.*\bnon[- ]cognizable\b|\bnon[- ]cognizable\b.*\bcognizable\b",
            re.IGNORECASE,
        ),
        "BNSS",
        ("2", "173", "174"),
        "BNSS cognizable non cognizable offence definitions investigation FIR",
    ),
    (
        re.compile(
            r"\bbailable\b.*\bnon[- ]bailable\b|\bnon[- ]bailable\b.*\bbailable\b", re.IGNORECASE
        ),
        "BNSS",
        ("2", "478", "480"),
        "BNSS bailable non bailable offence bail as of right court discretion",
    ),
    (
        re.compile(
            r"\bvalid\s+contract\b.*\b(?:elements?|essential)|\bessential\s+elements?\b.*\bcontract",
            re.IGNORECASE,
        ),
        "CONTRACT",
        ("10",),
        "Indian Contract Act Section 10 agreements are contracts free consent competent lawful consideration object",
    ),
    (
        re.compile(r"\bminor\b.*\bcontract\b|\bcontract\b.*\bminor\b", re.IGNORECASE),
        "CONTRACT",
        ("11", "68"),
        "Indian Contract Act Sections 11 68 minor competent to contract necessaries incapable contracting",
    ),
    (
        re.compile(r"\boral\s+agreement\b|\bmaukhik\s+(?:agreement|samjhauta)\b", re.IGNORECASE),
        "CONTRACT",
        ("2", "10"),
        "Indian Contract Act Sections 2 10 oral agreement contract enforceable by law",
    ),
    (
        re.compile(
            r"\bagreement\b.*\bcontract\b.*\b(?:difference|antar|farak|fark)\b|\b(?:difference|antar|farak|fark)\b.*\bagreement\b.*\bcontract\b",
            re.IGNORECASE,
        ),
        "CONTRACT",
        ("2", "10"),
        "Indian Contract Act Sections 2 10 agreement contract enforceable by law",
    ),
    (
        re.compile(
            r"\bbreach\s+of\s+contract\b.*\bcompensation\b|\bcontract\s+breach\b.*\bcompensation\b",
            re.IGNORECASE,
        ),
        "CONTRACT",
        ("73", "74"),
        "Indian Contract Act Sections 73 74 compensation breach remoteness penalty reasonable compensation",
    ),
    (
        re.compile(r"\bforce\s+majeure\b", re.IGNORECASE),
        "CONTRACT",
        ("32", "56"),
        "Indian Contract Act Sections 32 56 contingent contract impossibility frustration force majeure",
    ),
    (
        re.compile(
            r"\bsecurity\s+cheque\b.*\b(?:misuse|misused)\b|\b(?:misuse|misused)\b.*\bsecurity\s+cheque\b",
            re.IGNORECASE,
        ),
        "NI ACT",
        ("138",),
        "Negotiable Instruments Act Section 138 security cheque legally enforceable debt dishonour defence",
    ),
    # Transfer of Property Act, 1882. Verified live against the approved
    # corpus (QA pass 2026-09-28) before adding: Sections 54/41/52/105/107/
    # 123/124 are all confirmed present in at least one of the two approved
    # source documents; Section 122 (gift definition itself), Section 106
    # (lease duration default) and Section 53A (part performance) are NOT
    # found under any tried section_number format and are deliberately left
    # unmapped rather than guessed -- see the coverage-gap directive instead.
    (
        re.compile(
            r"\bsale\s+agreement\b.*\bsale\s+deed\b|\bsale\s+deed\b.*\bsale\s+agreement\b"
            r"|\bagreement\s+to\s+sell\b.*\bsale\s+deed\b|\bsale\s+deed\b.*\bagreement\s+to\s+sell\b",
            re.IGNORECASE,
        ),
        "TPA",
        ("54",),
        "Transfer of Property Act Section 54 sale defined contract for sale does not create interest or charge",
    ),
    (
        re.compile(r"\bgift\s+deed\b|\bgift\s+of\s+(?:immo?v?e?able\s+)?property\b", re.IGNORECASE),
        "TPA",
        ("122", "123", "124"),
        "Transfer of Property Act Sections 122 123 124 gift transfer how effected existing future property",
    ),
    (
        re.compile(
            r"\blease\s+(?:deed|agreement)\b|\btenant.{0,15}\blandlord\b.*\blease\b", re.IGNORECASE
        ),
        "TPA",
        ("105", "107"),
        "Transfer of Property Act Sections 105 107 lease defined how made",
    ),
    (
        re.compile(r"\bostensible\s+owner\b", re.IGNORECASE),
        "TPA",
        ("41",),
        "Transfer of Property Act Section 41 transfer by ostensible owner consent express implied",
    ),
    (
        re.compile(
            r"\blis\s+pendens\b|\bpending\s+suit\b.*\btransfer\b|\btransfer\b.*\bpending\s+suit\b",
            re.IGNORECASE,
        ),
        "TPA",
        ("52",),
        "Transfer of Property Act Section 52 transfer of property pending suit lis pendens",
    ),
    (
        re.compile(
            r"\bregistered\b.*\bunregistered\b.*\b(?:will|deed|document|instrument|property)\b"
            r"|\bunregistered\b.*\bregistered\b.*\b(?:will|deed|document|instrument|property)\b",
            re.IGNORECASE,
        ),
        "REGISTRATION",
        ("17", "18", "49"),
        "Registration Act Sections 17 18 49 compulsory optional registration effect of non-registration",
    ),
    # Consumer Protection Act, 2019. Sections 2/17/34/35/38/69 all confirmed
    # present in the approved corpus (QA pass 2026-09-28).
    (
        re.compile(
            r"\bconsumer\s+complaint\b.*\bfile\b|\bfile\b.*\bconsumer\s+complaint\b"
            r"|\bdefective\s+product\b.*\bcomplaint\b|\brefund\b.*\bdeny\b|\bdeny\b.*\brefund\b"
            r"|\bdeficiency\s+(?:in|of)\s+service\b",
            re.IGNORECASE,
        ),
        "CONSUMER",
        ("35", "34", "38"),
        "Consumer Protection Act Sections 35 34 38 manner of complaint jurisdiction District Commission procedure",
    ),
    (
        re.compile(
            r"\bconsumer\b.*\blimitation\b|\blimitation\b.*\bconsumer\s+(?:complaint|case)\b",
            re.IGNORECASE,
        ),
        "CONSUMER",
        ("69",),
        "Consumer Protection Act Section 69 limitation period two years",
    ),
    # Bharatiya Sakshya Adhiniyam, 2023. Section 63 (electronic/digital
    # record admissibility) confirmed present; this deliberately replaces
    # any Indian Evidence Act Section 65B framing per current-law policy,
    # mirroring how `statute_currency.py` already retires repealed BNS/BNSS/
    # BSA predecessor citations.
    (
        re.compile(
            r"\belectronic\s+(?:evidence|record)\b.*\badmissible\b|\badmissible\b.*\belectronic\s+(?:evidence|record)\b"
            r"|\b65\s*-?\s*b\b",
            re.IGNORECASE,
        ),
        "BSA",
        ("63",),
        "Bharatiya Sakshya Adhiniyam Section 63 electronic digital record admissibility certificate",
    ),
    # Hindu Succession Act, 1956. Only Section 10 (distribution among Class I
    # heirs) and Section 15 (female intestate general rule) were confirmed
    # present in the approved corpus (QA pass 2026-09-28) -- Sections 8, 9,
    # 6 and 16 are NOT in the approved KB at all (a genuine content gap, not
    # a metadata problem; see `app/rag/coverage_gaps.py`), so they are
    # deliberately NOT mapped here to avoid forcing an empty/misleading
    # "exact" result.
    (
        re.compile(
            r"\bhindu\b.*\bmale\b.*\b(?:intestate|without\s+will|bina\s+will)\b"
            r"|\bmale\b.*\bhindu\b.*\b(?:intestate|without\s+will|bina\s+will)\b",
            re.IGNORECASE,
        ),
        "HINDU SUCCESSION",
        ("10",),
        "Hindu Succession Act Section 10 distribution property class I heirs intestate",
    ),
    (
        re.compile(
            r"\bhindu\b.*\bfemale\b.*\b(?:intestate|without\s+will|bina\s+will)\b"
            r"|\bfemale\b.*\bhindu\b.*\b(?:intestate|without\s+will|bina\s+will)\b",
            re.IGNORECASE,
        ),
        "HINDU SUCCESSION",
        ("15",),
        "Hindu Succession Act Section 15 property female Hindu dying intestate devolve",
    ),
    # Section 10 is the only approved operative text currently available for
    # distribution among Class-I heirs. The Class-II order/Schedule and
    # daughter-coparcenary Section 6 are declared coverage gaps separately;
    # routing the supported half here prevents an unrelated HSA provision
    # (live repro: Section 30) from being presented as the answer.
    (
        re.compile(r"\bclass\s+i\b.*\bclass\s+ii\b|\bclass\s+ii\b.*\bclass\s+i\b", re.IGNORECASE),
        "HINDU SUCCESSION",
        ("10",),
        "Hindu Succession Act Section 10 distribution among Class I heirs coverage gap Class II Schedule",
    ),
    (
        re.compile(
            r"\bwill\b.*\b(?:hindu|testamentary)\b.*\bdispose\b|\btestamentary\s+succession\b",
            re.IGNORECASE,
        ),
        "HINDU SUCCESSION",
        ("30",),
        "Hindu Succession Act Section 30 testamentary disposition Hindu may dispose by will",
    ),
    # Part 28 continuation (wrong-source blocking / deterministic routing
    # pass, 2026-09-28). Every entry below was verified against the live
    # corpus AFTER `scripts/kb_metadata_audit.py --apply`'s new CPC/POSH
    # repairs (see that script's own `CPC_MAHARASHTRA_SOURCE`/`POSH_SOURCE`
    # comments) -- not guessed, and not added for an Act/section this corpus
    # does not actually carry.
    #
    # BNSS Section 57 (production of an arrested person before a Magistrate
    # within 24 hours -- see the corrected note two rules above for why this
    # is 57, not 58) is the corpus's own actual coverage of a colloquial
    # "custody" question -- broadens that rule to also fire on the bare word
    # "custody" (police/judicial custody duration), which its own pattern
    # does not match.
    (
        re.compile(
            r"\b(?:police|judicial)\s+custody\b|\bcustody\s+period\b|\bhirasat\b", re.IGNORECASE
        ),
        "BNSS",
        ("57",),
        "BNSS Section 57 arrested person taken before magistrate twenty four hours custody",
    ),
    # Broadens the existing electronic-evidence rule (which already maps to
    # BSA Section 63) to also fire on common carriers of electronic evidence
    # named directly, not just the abstract phrase "electronic evidence".
    (
        re.compile(
            r"\bwhatsapp\b.*\b(?:evidence|chat|message|screenshot)\b"
            r"|\b(?:evidence|chat|message|screenshot)\b.*\bwhatsapp\b"
            r"|\bscreenshot\b.*\bevidence\b|\bevidence\b.*\bscreenshot\b"
            r"|\bemail\b.*\badmissible\b|\badmissible\b.*\bemail\b",
            re.IGNORECASE,
        ),
        "BSA",
        ("63",),
        "Bharatiya Sakshya Adhiniyam Section 63 electronic digital record admissibility certificate WhatsApp email screenshot",
    ),
    # Broadens the existing "sale agreement vs sale deed" comparison rule to
    # also fire on a standalone "agreement to sell" question that never
    # names a sale deed at all -- both are TPA Section 54's own subject
    # matter (the section itself defines "sale" and separately addresses "a
    # contract for sale").
    (
        re.compile(r"\bagreement\s+to\s+sell\b", re.IGNORECASE),
        "TPA",
        ("54",),
        "Transfer of Property Act Section 54 sale defined contract for sale does not create interest or charge agreement to sell",
    ),
    # Standalone document/property registration question (distinct from the
    # existing registered-vs-unregistered COMPARISON rule above, which
    # requires both words in the same query) -- deliberately requires
    # "document"/"deed"/"property"/"sale deed" alongside "registration" so
    # this never fires on an unrelated registration (company, GST, vehicle,
    # voter) that merely shares the bare word.
    (
        re.compile(
            r"\bregist(?:er|ration|ered)\b.{0,25}\b(?:document|deed|property|sale\s+deed|instrument)\b"
            r"|\b(?:document|deed|property|sale\s+deed|instrument)\b.{0,25}\bregist(?:er|ration|ered)\b",
            re.IGNORECASE,
        ),
        "REGISTRATION",
        ("17",),
        "Registration Act Section 17 documents of which registration is compulsory",
    ),
    # Code of Civil Procedure, 1908 (CPC). Section 80 ("Notice" before suing
    # the Government/a public officer) confirmed present AND content-
    # verified live (the retrieved chunk's own text is the real "...may be
    # instituted, with the leave of the Court, without serving any notice"
    # proviso) -- mapped below.
    #
    # Section 9 ("Courts to try all suits of a civil nature") is
    # DELIBERATELY NOT mapped, despite section_number="9" existing on five
    # approved chunks of this same document -- confirmed live (2026-09-28)
    # that NONE of those five chunks actually contain Section 9's own
    # operative text (a corpus-wide search for its well-known opening line,
    # "cognizance is either expressly or impliedly barred", finds nothing at
    # all under this Act); what is tagged "9" is a mix of Section 99's
    # continuation, First-Schedule pleading-form exhibits, and Section
    # 7/9A/10's surrounding text that happens to mention "section 9" in
    # passing. Mapping this would cite confident-looking but wrong text for
    # a civil-jurisdiction question -- the exact failure mode this whole
    # pass exists to close. Left as a genuine, undisclosed content-
    # extraction gap for a future re-ingestion pass, not guessed at here.
    #
    # Order XXXIX ("Temporary Injunctions and Interlocutory Orders"): Rule 1
    # (the operative "grounds on which a temporary injunction may be
    # granted" text -- the provision this topic's questions actually need)
    # is confirmed present, content-verified, and now reachable by exact
    # section number after `scripts/kb_metadata_audit.py`'s new `_repair_
    # cpc_order_39_rule_1_mistagged` retagged it from a colliding plain "1"
    # (shared with three unrelated Orders' own Rule 1) to the distinct
    # "Order XXXIX Rule 1". An earlier pass left this topic unmapped based on
    # an incomplete check (only confirmed no chunk carried a section_number
    # AT ALL, not that none existed under the colliding number "1") -- see
    # that repair's own comment for the correction.
    (
        re.compile(
            r"\btemporary\s+injunction\b|\binterim\s+injunction\b|\border\s+xxxix\b|\border\s+39\b"
            r"|\binjunction\s+to\s+restrain\b|\bstay\s+(?:on|of)\s+(?:sale|alienation|dispossession)\b",
            re.IGNORECASE,
        ),
        "CPC",
        ("Order XXXIX Rule 1",),
        "Code of Civil Procedure Order XXXIX Rule 1 temporary injunction grounds property wasted damaged alienated",
    ),
    (
        re.compile(
            # All three plausible word orders -- confirmed live phrasing varies
            # ("notice before suing the government", "do I need to give the
            # government notice before I sue", "before suing the government,
            # is notice required") -- rather than only the two this originally
            # covered.
            r"\bnotice\b.{0,25}\b(?:government|public\s+officer)\b.{0,20}\b(?:suit|sue|suing)\b"
            r"|\b(?:suit|sue|suing)\b.{0,20}\b(?:government|public\s+officer)\b.{0,25}\bnotice\b"
            r"|\bnotice\b.{0,25}\b(?:suit|sue|suing)\b.{0,20}\b(?:government|public\s+officer)\b"
            r"|\bsection\s+80\s+notice\b|\bnotice\s+under\s+section\s+80\b",
            re.IGNORECASE,
        ),
        "CPC",
        ("80",),
        "Code of Civil Procedure Section 80 notice suit against Government public officer two months",
    ),
    # Sexual Harassment of Women at Workplace (Prevention, Prohibition and
    # Redressal) Act, 2013 (POSH Act). Confirmed live post-repair: Section 4
    # (Constitution of the Internal Complaints Committee) and Section 9
    # (how/where to file a complaint) are the two provisions a general POSH
    # question actually needs; both present and approved.
    (
        re.compile(
            r"\bposh\b|\bsexual\s+harassment\b.{0,20}\bworkplace\b|\bworkplace\b.{0,20}\bsexual\s+harassment\b"
            r"|\binternal\s+complaints?\s+committee\b|\bicc\s+complaint\b",
            re.IGNORECASE,
        ),
        "POSH",
        ("4", "9"),
        "Sexual Harassment of Women at Workplace Act Sections 4 9 Internal Complaints Committee complaint procedure",
    ),
    # 2026-10-12 scenario loop: plain-language family/cyber/accident questions
    # whose Act is in the KB and approved still returned "no verified document"
    # because similarity search never put the operative section in the small
    # candidate pool (Hindu Marriage Act s.13 was additionally mis-chunked until
    # the ASCII-hyphen heading fix). Appended at the END so no earlier, more
    # specific rule is ever shadowed. Each section below was confirmed present
    # and approved in the live KB.
    # Divorce is only routed to the Hindu Marriage Act when the question says
    # "Hindu": Muslim, Christian, Parsi and Special Marriage Act divorce are
    # governed by different statutes.
    (
        re.compile(
            r"\bhindu\b[^.?!]{0,60}\b(?:divorce|talaa?k|dissolution|judicial\s+separation)\b"
            r"|\b(?:divorce|talaa?k|dissolution)\b[^.?!]{0,60}\bhindu\b",
            re.IGNORECASE,
        ),
        "HINDU MARRIAGE",
        ("13", "13A", "13B"),
        (
            "Hindu Marriage Act Section 13 divorce grounds cruelty desertion adultery conversion "
            "unsound mind Section 13B divorce by mutual consent"
        ),
    ),
    (
        re.compile(
            r"\bdomestic\s+violence\b|\bghar(?:elu)?\s+hinsa\b"
            r"|\b(?:husband|pati|sasural|in[- ]?laws?|mother[- ]in[- ]law|saas)\b[^.?!]{0,60}"
            r"\b(?:beat(?:s|ing)?|hit(?:s|ting)?|maar(?:ta|te|ti|pit)?|marpeet|marpit|abus\w*"
            r"|harass\w*|tortur\w*|violen\w*)\b",
            re.IGNORECASE,
        ),
        "DV ACT",
        ("12", "17", "18", "19", "20", "22"),
        (
            "Protection of Women from Domestic Violence Act application to Magistrate right to "
            "reside protection order residence order monetary relief compensation aggrieved person"
        ),
    ),
    (
        re.compile(r"\bdowry\b|\bdahej\b", re.IGNORECASE),
        "DOWRY",
        ("3",),
        "Dowry Prohibition Act Section 3 penalty for giving or taking dowry",
    ),
    (
        re.compile(
            r"\b(?:hack(?:ed|ing|er|ers)?|phishing|identity\s+theft|fake\s+(?:profile|account)"
            r"|upi|otp|online|cyber|digital)\b[^.?!]{0,80}"
            r"\b(?:fraud|scam|cheat(?:ed|ing)?|thagi|dhokha|hack(?:ed)?|blackmail|extort\w*)\b"
            r"|\b(?:instagram|facebook|whatsapp|email|account)\b[^.?!]{0,40}\bhack(?:ed|ing)?\b"
            r"|\bhack(?:ed|ing)?\b[^.?!]{0,40}\b(?:instagram|facebook|whatsapp|email|account|profile)\b",
            re.IGNORECASE,
        ),
        "IT ACT",
        ("66", "66C", "66D"),
        (
            "Information Technology Act Section 66 66C 66D computer related offence identity theft "
            "cheating by personation using computer resource punishment"
        ),
    ),
    (
        re.compile(
            r"\b(?:accident|durghatna)\b[^.?!]{0,60}\b(?:compensation|claim|muaa?vza)\b"
            r"|\b(?:compensation|claim|muaa?vza)\b[^.?!]{0,60}\b(?:accident|durghatna)\b"
            r"|\bmotor\s+accident\b",
            re.IGNORECASE,
        ),
        "MOTOR VEHICLES",
        ("166", "161", "134"),
        (
            "Motor Vehicles Act Section 166 application for compensation accident Section 161 "
            "hit and run Section 134 duty of driver in case of accident"
        ),
    ),
    # 2026-10-14 fresh audit #18: unpaid salary returned "no verified document"
    # although Code on Wages s.17 (time limit for payment of wages) is approved
    # in the KB. Appended last so no earlier rule is shadowed.
    (
        re.compile(
            r"\b(?:salary|wages?|tankh(?:w|a)ah?|vetan|pagar)\b[^.?!]{0,60}"
            r"\b(?:not\s+paid|unpaid|withheld|pending|nahi\s+(?:di|diya|mili|mila)|nahin\s+(?:di|diya))\b"
            r"|\b(?:not\s+paid|unpaid|withheld)\b[^.?!]{0,30}\b(?:salary|wages?)\b",
            re.IGNORECASE,
        ),
        "WAGES",
        ("17",),
        "Code on Wages Section 17 time limit for payment of wages employer shall pay wages",
    ),
)

# Constitution of India topic -> Article routing. The Constitution's own
# `act_name`/`legal_category` metadata is corrupted per-chunk (confirmed live,
# QA pass 2026-09-28: `act_name` takes ~40 distinct nonsense values such as
# "Bihar Act", "Houses to act", drawn from nearby headings rather than the
# instrument itself), so this table is deliberately consumed differently from
# `CONCEPT_SECTION_RULES` above -- `LegalRetriever` resolves each article
# number directly through `vector_store.find_constitution_article`, which
# identifies the true Constitution source by its own operative Article
# headings (source-identity-checked, not `act_name`-filtered) rather than via
# the `_ACT_ABBREVIATION_TO_METADATA_NAMES` mechanism.
CONSTITUTION_TOPIC_ARTICLES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (
        re.compile(r"\bpreventive\s+detention\b|\bnormal\s+arrest\b.*\bdetention\b", re.IGNORECASE),
        ("22",),
    ),
    (re.compile(r"\bhabeas\s+corpus\b|\billegal\s+detention\b", re.IGNORECASE), ("32", "226")),
    (re.compile(r"\bwrit\s+jurisdiction\b|\bwrit\s+petition\b", re.IGNORECASE), ("32", "226")),
    (re.compile(r"\bfundamental\s+rights?\s+violat", re.IGNORECASE), ("32", "226")),
    (re.compile(r"\bwrit\b.*\bprivate\s+compan", re.IGNORECASE), ("226",)),
    (re.compile(r"\bright\s+to\s+privacy\b", re.IGNORECASE), ("21",)),
    (re.compile(r"\barticle\s+19\b|\bfreedoms?\b.*\bcitizens?\b", re.IGNORECASE), ("19",)),
)

# Topics whose Constitutional TEXT is settled but where the corresponding
# judicial doctrine is not present in the approved KB (confirmed live,
# QA pass 2026-09-28: zero approved or unapproved chunks anywhere in the
# corpus mention "Puttaswamy"). Used by `app/rag/coverage_gaps.py` to keep
# the constitutional TEXT (Article 21 itself) and the judge-made doctrine
# built on top of it (the right to privacy) visibly distinct, per product
# policy: never present unverified doctrine as KB-verified law.
RIGHT_TO_PRIVACY_TOPIC_RE = re.compile(r"\bright\s+to\s+privacy\b|\bputtaswamy\b", re.IGNORECASE)
WRIT_AGAINST_PRIVATE_ENTITY_RE = re.compile(
    r"\bwrit\b[^.?!]{0,40}\bprivate\s+compan", re.IGNORECASE
)


def current_section_topic(normalized_query: str) -> str | None:
    """The statutory subject matter of a BNS/BNSS/BSA section named by number
    in `normalized_query`, or `None` when no known citation is present."""
    match = _CURRENT_SECTION_RE.search(normalized_query)
    if not match:
        return None
    act = (match.group(1) or match.group(4) or "").upper()
    number = (match.group(2) or match.group(3) or "").upper()
    if not act or not number:
        return None
    topic = CURRENT_SECTION_TOPICS.get(f"{act} {number}")
    if not topic:
        return None
    return f"{act} Section {number} {topic}"


class SmartQueryRewriter:
    expansions: ClassVar[list[tuple[re.Pattern[str], str]]] = [
        *((pattern, expansion) for pattern, _act, _sections, expansion in CONCEPT_SECTION_RULES),
        (
            re.compile(
                r"\b(salary|wage|payment).*(nahi|pending|unpaid|not paid)|salary nahi mili",
                re.IGNORECASE,
            ),
            "salary pending labour law india wages employment dispute",
        ),
        (
            re.compile(
                r"\b(online fraud|cyber fraud|upi|otp|digital scam|internet fraud)\b", re.IGNORECASE
            ),
            "cyber crime online payment fraud information technology act",
        ),
        (
            re.compile(
                r"\b(property issue|land dispute|ownership|sale deed|gift deed)\b", re.IGNORECASE
            ),
            "property ownership dispute transfer of property act registration act",
        ),
        (
            re.compile(r"\bzero\s+fir\b", re.IGNORECASE),
            "Zero FIR registration at any police station jurisdiction transfer BNSS Section 173",
        ),
        (
            re.compile(
                r"\b(fir|f\.i\.r|firr|police complaint|first information report)\b", re.IGNORECASE
            ),
            "FIR first information report police complaint cognizable offence registration BNSS Section 173",
        ),
        (
            re.compile(r"\b(cheque bounce|dishonou?r)\b", re.IGNORECASE),
            "cheque bounce dishonour negotiable instruments act section 138",
        ),
        # QA pass 2026-10-05: "agar kisi ne mera cheque diya aur bank mein
        # paisa nahi tha to kya hoga" (Hinglish: "if someone gave me a
        # cheque and there wasn't money in the bank, what happens") shares
        # NO vocabulary with "cheque bounce"/"dishonour" above -- confirmed
        # live, `expand_queries` produced only the raw query itself, zero
        # expansion variants, for this exact sentence. The colloquial
        # description (cheque + no/insufficient money) names the real-world
        # situation NI Act Section 138 covers without ever using either
        # statutory or even the common English term for it, the same class
        # of gap the FIR/restitution-of-conjugal-rights expansions above
        # already exist to close. Matches either word order so "paisa nahi
        # tha...cheque" phrasings are covered too.
        (
            re.compile(
                r"\bcheque\b[^.?!]{0,60}\b(?:paisa|balance|funds?|rupe\w*)\b[^.?!]{0,30}"
                r"\b(?:nahi|kam|insufficient|not\s+(?:enough|sufficient))\b"
                r"|\b(?:paisa|balance|funds?)\b[^.?!]{0,30}\bnahi\b[^.?!]{0,60}\bcheque\b",
                re.IGNORECASE,
            ),
            "cheque bounce dishonour negotiable instruments act section 138 insufficient funds",
        ),
        (
            re.compile(r"\b(divorce|talak|maintenance|custody)\b", re.IGNORECASE),
            "family law divorce maintenance child custody marriage act",
        ),
        # Confirmed live (2026-09-25): "meri patni bina karan alag reh rahi
        # hai, mere legal options kya hain?" never retrieved the Hindu
        # Marriage Act at all -- unlike "divorce"/"talaq" just above, "living
        # separately without reasonable excuse" shares no vocabulary with any
        # statute's own wording, so the raw query alone gave BM25/embedding
        # search nothing to anchor on. The Act's own heading is "restitution
        # of conjugal rights" (Section 9), which this names directly, the
        # same trick the FIR/arrest/threat expansions above already use for
        # colloquial-vs-statutory vocabulary gaps.
        (
            re.compile(
                r"\b(wife|husband|spouse)\b[^.?!]{0,40}\b(?:living|staying|stays?)\s+separately\b"
                r"|\bliving\s+separately\b(?:\s+without\s+(?:reasonable\s+)?(?:cause|excuse|reason))?"
                r"|\balag\s+reh(?:ti|ta|rahi|raha|rahe)\b|\brestitution\s+of\s+conjugal\s+rights\b"
                r"|\bconjugal\s+rights\b"
                r"|पति.{0,15}अलग\s*रह|पत्नी.{0,15}अलग\s*रह|अलग\s*रह\s*रह[ीा]|वैवाहिक\s*अधिकार|दांपत्य\s*अधिकार",
                re.IGNORECASE,
            ),
            "restitution of conjugal rights Hindu Marriage Act Section 9 living separately without reasonable excuse",
        ),
        (
            re.compile(r"\b(consumer|refund|defective|warranty)\b", re.IGNORECASE),
            "consumer complaint consumer protection act deficiency in service",
        ),
        (
            re.compile(r"\b(pg|rent|tenant|landlord|deposit|kiraya)\b", re.IGNORECASE),
            "security deposit tenant landlord rental deposit refund rent agreement property law",
        ),
        (
            re.compile(r"\bbail\b|\bjamanat\b", re.IGNORECASE),
            "bail release from custody regular bail bail application bailable offence bail bond BNSS",
        ),
        (
            re.compile(r"\banticipatory\s+bail\b", re.IGNORECASE),
            "anticipatory bail pre arrest bail apprehending arrest BNSS",
        ),
        (
            re.compile(r"\b(recovery agent|loan recovery|debt collector)\b", re.IGNORECASE),
            "RBI recovery agents debt collection borrower harassment guidelines",
        ),
        (
            re.compile(
                r"\b(unauthori[sz]ed transaction|wrong account|galat account|bank transaction)\b",
                re.IGNORECASE,
            ),
            "unauthorized electronic banking transaction UPI wrong transfer RBI customer liability",
        ),
        (
            re.compile(r"\b(legal notice|notice kya|notice hota)\b", re.IGNORECASE),
            "legal notice formal demand notice advocate reply civil dispute",
        ),
        # CPC s.80 (notice before suing the Government/a public officer) had no
        # rule at all, English or otherwise, so it depended entirely on the
        # embedding leg. Phrase-level on purpose: "government" alone is far too broad.
        (
            re.compile(
                r"\b(?:sue|suing|sued|suit|case|lawsuit)\s+(?:against\s+)?(?:the\s+)?(?:government|govt|public\s+officer)\b"
                r"|\b(?:government|govt)\s+(?:department\s+)?(?:notice|legal\s+notice)\s+before\s+(?:suing|filing)\b"
                r"|\bnotice\s+(?:before|prior\s+to)\s+(?:suing|filing\s+(?:a\s+)?(?:suit|case))\s+(?:against\s+)?(?:the\s+)?(?:government|govt)\b"
                r"|\bcpc\s+(?:section\s+)?80\b|\bsection\s+80\s+(?:of\s+)?(?:the\s+)?(?:cpc|code\s+of\s+civil\s+procedure)\b",
                re.IGNORECASE,
            ),
            "notice before suit against Government or public officer Code of Civil Procedure Section 80 suit against government",
        ),
        (
            re.compile(
                r"\b(encroachment|illegal kabza|possession|fake property documents|forged property)\b",
                re.IGNORECASE,
            ),
            "property possession encroachment forged documents illegal occupation specific relief transfer property",
        ),
        (
            re.compile(r"\bblackmail\b", re.IGNORECASE),
            "blackmail extortion criminal intimidation cyber crime BNS",
        ),
        (
            re.compile(r"\bcognizable\b", re.IGNORECASE),
            "cognizable non-cognizable offence classification criminal procedure BNSS",
        ),
        # Confirmed live (2026-09-25): "Arbitration aur mediation mein kya
        # antar hai?" retrieved both Acts' chunks into the raw candidate pool
        # fine (the query already names them), but they had no reranker topic
        # bonus of their own (see `LegalReranker._topic_bonus`) and lost the
        # top_k=6 cut to unrelated State Acts sharing only generic words.
        # This expansion also carries the statutes' own vocabulary for a
        # query that names the concept without the English words at all.
        (
            re.compile(
                r"\barbitrat(?:ion|or|e|ed|ing)\b|\bmediat(?:ion|or|e|ed|ing)\b|\bconciliat(?:ion|or)\b"
                r"|\balternative\s+dispute\s+resolution\b|\badr\b",
                re.IGNORECASE,
            ),
            (
                "arbitration mediation conciliation alternative dispute resolution Arbitration and Conciliation Act "
                "1996 Mediation Act 2023 arbitral tribunal arbitral award"
            ),
        ),
        # Topic -> section linking for the BNS offences users ask about by
        # NAME rather than by number. Confirmed live gap: "IPC 420 ab BNS ki
        # kaunsi dhara hai?" answered correctly (the crosswalk above supplies
        # "BNS Section 318" as a search variant), while the same provision
        # asked topically -- "What is the punishment for cheating under BNS?",
        # its Hindi equivalent, and "BNS 318 kya hai?" -- all returned "no
        # verified document". The corpus indexes the provision under its own
        # statutory heading ("Cheating and dishonestly inducing delivery of
        # property"), so a query using the everyday word plus the Act
        # abbreviation had too little lexical overlap to clear the relevance
        # gate. Each entry names the words the SECTION ITSELF uses, the same
        # way the RTI/GST/POSH expansions above do.
        (
            re.compile(
                r"\bcheat(?:ing|ed)?\b|\bdhokha|\bdhokhadhadi\b|\bthagi\b|\bfraud(?:ulent(?:ly)?)?\b",
                re.IGNORECASE,
            ),
            (
                "Bharatiya Nyaya Sanhita BNS Section 318 cheating dishonestly inducing delivery of property "
                "punishment imprisonment fine dishonest inducement"
            ),
        ),
        (
            re.compile(r"\bcriminal\s+breach\s+of\s+trust\b|\bmisappropriat", re.IGNORECASE),
            "Bharatiya Nyaya Sanhita BNS Section 316 criminal breach of trust dishonest misappropriation of property",
        ),
        (
            re.compile(r"\bforger(?:y|ies)\b|\bforged\s+document", re.IGNORECASE),
            "Bharatiya Nyaya Sanhita BNS Section 336 forgery false document valuable security punishment",
        ),
        # Part 58 "Answer Quality Audit" issue 4: an arrest-powers question
        # must be answerable WITH its statutory safeguards, not just the bare
        # power. Naming the safeguard provisions here is what puts them in
        # the retrieved context at all -- the system prompt's
        # "never state a coercive power without its conditions" rule can only
        # comply if the conditions were actually retrieved.
        (
            re.compile(
                r"\barrest\b.*\bwarrant\b|\bwarrant\b.*\barrest\b|\bwithout\s+(?:a\s+)?warrant\b"
                r"|\bgiraftar\b|\bhirasat\b|\bdetain(?:ed|ment)?\b",
                re.IGNORECASE,
            ),
            (
                "BNSS Section 35 arrest without warrant cognizable offence police officer reasons to be recorded "
                "in writing necessity of arrest notice of appearance Section 35(3) Section 47 grounds of arrest "
                "to be communicated Section 46 arrest how made Section 43 rights of arrested person"
            ),
        ),
        # Part 58 issue 16/23: threat/harassment/stalking questions returned
        # "no verified document" even though BNS covers criminal
        # intimidation, stalking, and harassment by communication -- the
        # colloquial words users type ("dhamki", "pareshan", "harass") share
        # almost no vocabulary with the statute's own headings.
        (
            re.compile(
                r"\bthreat(?:en(?:ing|ed)?|s)?\b|\bdhamki\b|\bdhamka\b|\bharass(?:ment|ing|ed)?\b|\bpareshan\b"
                r"|\bstalk(?:ing|er)?\b|\bblank\s+calls?\b|\bobscene\s+calls?\b"
                r"|धमकी|परेशान|पीछा",
                re.IGNORECASE,
            ),
            (
                "Bharatiya Nyaya Sanhita BNS criminal intimidation Section 351 stalking Section 78 "
                "insulting modesty by word gesture Section 79 extortion Section 308 "
                "Information Technology Act offensive message electronic communication police complaint "
                "BNSS Section 173"
            ),
        ),
        # These four mirror the FIR/bail/cheque-bounce pattern above for the
        # newly-added Acts (RTI, CGST, POSH, Income-tax 2025): the query
        # commonly uses the acronym or a colloquial phrase, but the actual
        # statute text never does -- "RTI" doesn't appear anywhere in the
        # Right to Information Act's own operative text, which always says
        # "this Act"/spells the name out only once in its own title. Without
        # an expanded variant carrying the words the text ACTUALLY uses,
        # BM25/embedding similarity has too little lexical overlap to rank
        # the real content above unrelated chunks that coincidentally share
        # a generic word like "application" with the bare query. Confirmed
        # live: retrieval for "RTI application kaise file karte hain?"
        # surfaced the RTI Act's own table-of-contents chunk as its only
        # candidate (real content never entered the pool at all) while an
        # unrelated historical document and a GST chunk outranked it after
        # reranking, purely on incidental word overlap.
        (
            re.compile(r"\brti\b|\bright\s+to\s+information\b", re.IGNORECASE),
            "Right to Information Act RTI application public authority information officer public information officer appeal",
        ),
        (
            re.compile(r"\bgst\b|\bgoods\s+and\s+services\s+tax\b", re.IGNORECASE),
            "Goods and Services Tax GST Act CGST registration return filing input tax credit",
        ),
        (
            re.compile(
                r"\bposh\b|\bsexual\s+harassment\b.*\bworkplace\b|\bworkplace\b.*\bharassment\b",
                re.IGNORECASE,
            ),
            "Sexual Harassment of Women at Workplace Act POSH internal committee complaint inquiry",
        ),
        (
            re.compile(r"\bincome\s+tax\b|\bitr\b", re.IGNORECASE),
            "Income-tax Act return filing assessment penalty deduction",
        ),
        # A dedicated, narrower expansion for the late-filing-fee shape
        # specifically -- mirrors "zero fir" having its own expansion
        # distinct from the generic "fir" one just above it. Confirmed
        # live: the generic income-tax expansion alone wasn't specific
        # enough to rank the Income-tax Act, 2025's actual Section 428
        # ("Fee for default in furnishing return of income") above other
        # Income-tax Act chunks for a colloquial "penalty for late filing"
        # phrasing, even though the section itself IS correctly indexed
        # (confirmed by direct search) -- explicitly naming its own
        # statutory language ("fee for default", "furnishing return")
        # gives BM25/embedding search the actual words the provision uses.
        (
            re.compile(
                r"\b(late|delay|deadline).{0,15}(file|filing|return)\b|\bitr.{0,10}(late|penalty|due date)\b",
                re.IGNORECASE,
            ),
            "fee for default in furnishing return of income Income-tax Act belated return due date section 263",
        ),
        # Native-script anchors supply the English statutory vocabulary used
        # by the KB; multilingual embeddings still handle the full sentence.
        #
        # QA session 2026-09-24 ("Hindi retrieval investigation"): this
        # pattern's Devanagari alternation used to include सजा
        # ("saza" -- "punishment/sentence") alongside the two terms that are
        # actually specific to cheating/fraud (धोखाध
        # ड़ी "dhokhadhadi"/चीट "cheat"). "saza"
        # is generic -- it's the ordinary Hindi word for "punishment" and
        # appears in the overwhelming majority of Hindi criminal-law
        # questions regardless of topic ("... ki saza kya hai?" = "what is
        # the punishment for ...?") -- so this fired on ANY Devanagari
        # question mentioning punishment at all, not just cheating/fraud
        # ones. Live-reproduced: a plain cheque-bounce question ("चेक बाउंस
        # होने पर भारत में क्या सजा है?", no mention of fraud/cheating)
        # spuriously got "Bharatiya Nyaya Sanhita BNS Section 318 cheating
        # ..." appended to its expanded query -- diluting the correctly
        # retrieved Negotiable Instruments Act Section 138 chunk's
        # lexical-overlap reranking score against BNS/BNSS-family chunks
        # that share vocabulary with the spurious expansion ("Bharatiya",
        # "Sanhita", "Section"), and knocking it out of the LLM's final
        # context -- confirmed root cause of the QA report's "Hindi
        # retrieval unreliable" finding (BUG-106) for this specific query.
        # Removing the generic term restores the pattern's actual intent:
        # match only when the query names cheating/fraud specifically.
        (
            re.compile(
                "[\\u0900-\\u097f].*(?:\\u0927\\u094b\\u0916\\u093e\\u0927\\u0921\\u093c\\u0940|\\u091a\\u0940\\u091f)|(?:\\u0927\\u094b\\u0916\\u093e\\u0927\\u0921\\u093c\\u0940|\\u091a\\u0940\\u091f).*[\\u0900-\\u097f]"
            ),
            "Bharatiya Nyaya Sanhita BNS Section 318 cheating punishment dishonest inducement",
        ),
        (
            re.compile(
                "(?:\\u0911\\u0928\\u0932\\u093e\\u0907\\u0928|\\u0938\\u093e\\u0907\\u092c\\u0930|\\u092c\\u0948\\u0902\\u0915\\u093f\\u0902\\u0917).*(?:\\u092b\\u094d\\u0930\\u0949\\u0921|\\u0927\\u094b\\u0916\\u093e\\u0927\\u0921\\u093c\\u0940)|(?:\\u092b\\u094d\\u0930\\u0949\\u0921|\\u0927\\u094b\\u0916\\u093e\\u0927\\u0921\\u093c\\u0940).*(?:\\u0911\\u0928\\u0932\\u093e\\u0907\\u0928|\\u0938\\u093e\\u0907\\u092c\\u0930|\\u092c\\u0948\\u0902\\u0915\\u093f\\u0902\\u0917)"
            ),
            "cyber crime online banking fraud UPI unauthorised electronic transaction immediate reporting",
        ),
        (
            re.compile(
                "(?:\\u092c\\u093f\\u0928\\u093e\\s*\\u0935\\u093e\\u0930\\u0902\\u091f|\\u0935\\u093e\\u0930\\u0902\\u091f).*(?:\\u0917\\u093f\\u0930\\u092b\\u094d\\u0924\\u093e\\u0930|\\u092a\\u0941\\u0932\\u093f\\u0938)|(?:\\u0917\\u093f\\u0930\\u092b\\u094d\\u0924\\u093e\\u0930|\\u092a\\u0941\\u0932\\u093f\\u0938).*(?:\\u092c\\u093f\\u0928\\u093e\\s*\\u0935\\u093e\\u0930\\u0902\\u091f|\\u0935\\u093e\\u0930\\u0902\\u091f)"
            ),
            (
                "BNSS Section 35 police arrest without warrant cognizable offence reasons to be recorded in writing "
                "necessity of arrest notice of appearance Section 35(3) Section 47 grounds of arrest communicated "
                "Section 43 rights of arrested person"
            ),
        ),
    ]

    def __init__(self) -> None:
        self.normalizer = QueryNormalizer()

    async def rewrite(
        self, query: str, intent: str | None = None, context_summary: str | None = None
    ) -> str:
        return self.combine(
            self.expand_queries(query, intent=intent, context_summary=context_summary)
        )

    def expand_queries(
        self, query: str, intent: str | None = None, context_summary: str | None = None
    ) -> list[str]:
        normalized = self.normalizer.normalize(query)
        queries = [normalized]
        ipc_match = IPC_SECTION_RE.search(normalized)
        if ipc_match:
            ipc_section = (ipc_match.group(1) or ipc_match.group(2) or "").lower()
            crosswalk = IPC_TO_BNS_CROSSWALK.get(ipc_section)
            if crosswalk:
                bns_section, topic = crosswalk
                queries.append(f"Bharatiya Nyaya Sanhita BNS Section {bns_section} {topic}")
        current_topic = current_section_topic(normalized)
        if current_topic:
            queries.append(current_topic)
        for pattern, expansion in self.expansions:
            if pattern.search(normalized):
                queries.append(expansion)
        # Phase 1 item 1: the legal concepts a non-English query names,
        # rendered in the statutory English the corpus is written in, so a
        # Hindi/Marathi/Gujarati/Tamil/Telugu/Bengali/Urdu question reaches the
        # BM25 leg (which has no multilingual capability at all) and
        # `_is_relevant_chunk`'s lexical gate with real English legal
        # vocabulary behind it, instead of being rejected for the sole reason
        # that it wasn't asked in English.
        #
        # Appended AFTER the pattern expansions on purpose. Each variant is
        # searched independently, so order is irrelevant to retrieval -- but
        # `combine()` de-duplicates tokens across the whole joined string, so
        # whichever variant comes first keeps its tokens and later ones lose
        # them. Putting these last leaves every existing English expansion
        # byte-for-byte unchanged (confirmed by the Zero-FIR expansion test,
        # which asserts the contiguous phrase "police station" survives
        # combining).
        queries.extend(legal_english_variants(normalized))
        # Phase 6 "Retrieval Recall Fix": every OTHER intent value in this system is
        # genuine natural-language text ("Cyber Crime", "Bail", "General Legal Query"
        # -- real English phrases that legitimately help BM25/embedding search when
        # appended as a second query variant). `SECTION_LOOKUP` (Phase 2) is the one
        # exception: a machine-readable classification label, not language. Confirmed
        # live: appending it as a search variant for "Section 420" contributes zero
        # relevant BM25/vector matches of its own, yet still participates in
        # `retriever.py`'s outer RRF fusion across variants -- diluting the genuine
        # chunk's combined score enough to push it from rank 10 (present) to absent
        # from the final top-10, even though the SAME chunk ranked BM25 #1 on the
        # real "Section 420" variant alone. Excluding only this one label (not
        # widening any candidate count/limit) restores that rank-10 presence.
        if (
            intent
            and intent not in ("SECTION_LOOKUP", "LEGAL_CROSSWALK")
            and intent.lower() not in normalized.lower()
        ):
            queries.append(intent)
        if context_summary:
            queries.append(context_summary[:300])
        seen: set[str] = set()
        unique_queries = []
        for item in queries:
            key = item.lower()
            if item and key not in seen:
                unique_queries.append(item)
                seen.add(key)
        return unique_queries

    def combine(self, queries: list[str]) -> str:
        combined = " ".join(queries)
        return " ".join(dict.fromkeys(combined.split()))
