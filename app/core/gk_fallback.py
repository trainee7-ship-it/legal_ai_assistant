"""Controlled General Knowledge (GK) fallback for legal queries that clear
zero chunks from the Knowledge Base.

The strict-RAG guardrail (`app.core.constants.NO_VERIFIED_CONTEXT_MESSAGES`,
enforced end-to-end by `app.services.safe_decline`) stays exactly as it is:
an answer grounded in retrieved KB chunks is still never abandoned in favor
of this. This module only fires in the branch that already produces the bare
"no verified document" refusal -- i.e. retrieval found nothing usable -- and
even there it is opt-in (`settings.general_knowledge_fallback_enabled`,
default off) and gated before anything reaches the user:

1. `eligible()` refuses for any question the fixed, human-authored
   safety-guidance categories in `app.core.fallback_guidance` already cover
   (domestic violence, threats, cyber/financial fraud) -- those hardcoded
   helplines and steps are safer than a freeform LLM answer for a
   safety-critical situation. A question for a specific section, or about the
   CURRENT state of the law / a current office holder, IS answered now (the
   product decision is "out of KB must never be the end of the road"), but an
   answer to a currency-sensitive question carries an extra "may be outdated,
   confirm from an official source" note (`needs_currency_note`).
2. The model is instructed to self-report a confidence level as the first
   line of its response and to cite nothing it was not asked about --
   `_CONFIDENCE_TAG_RE`/`_CITATION_LIKE_RE` below parse and enforce that
   mechanically rather than trusting prompt compliance alone: a `LOW`
   self-rating, a missing tag, a code block, or citation-shaped text the user
   did not themselves supply discards the whole response and the caller falls
   back to the ordinary strict-RAG refusal.
3. A request that is not about law at all (code, recipes, ...) is not
   answered: the model flags it `OFF_TOPIC` and a short, dynamically
   generated "I am a legal assistant, I cannot help with X" reply is returned
   instead (`OffTopicAnswer`, never labeled as general legal knowledge).
4. Whatever survives is never presented as if it came from the Knowledge
   Base: the answer is followed by a fixed "General Legal Knowledge" label and
   disclaimer, in the user's language, and the caller (`ChatService`) marks
   the response with `general_knowledge_used` rather than folding it into a
   grounded answer.
"""

import re

import structlog

from app.core.config import settings
from app.core.constants import (
    general_knowledge_currency_note,
    general_knowledge_disclaimer,
    general_knowledge_label,
)
from app.core.fallback_guidance import detect_category
from app.llm.base import ChatMessage, LLMProvider
from app.llm.deadline import call_with_hard_timeout
from app.rag.statutory_periods import find_periods

log = structlog.get_logger(__name__)

# Cues that the user wants the CURRENT/latest state of the law, or names a
# recent change. Such a question is still answered, but with an explicit
# "may be outdated" note (see `needs_currency_note`).
_CURRENCY_CUE_RE = re.compile(
    r"\b(latest|current(ly)?|up[- ]?to[- ]?date|recently|newly|updated?)\b"
    r"|\b(recent|new|latest)\s+amendment\b"
    r"|\bas\s+of\s+(today|now|this\s+year|\d{4})\b"
    r"|अभी\s*का|नया\s*(कानून|संशोधन)|ताज़ा|हालिया|वर्तमान|मौजूदा"
    r"|\b(latest|naya|vartaman|abhi\s*ka|maujuda)\s*kanoon\b",
    re.IGNORECASE,
)

# "Who is the PM / CJI / President ...": the answer changes over time even
# without the word "current".
_OFFICE_HOLDER_RE = re.compile(
    r"\b(who\s+is|who's|kaun\s+hai|kaun\s+hain|kaun)\b.{0,60}?"
    r"\b(pm|prime\s+minister|president|vice[- ]?president|cji|chief\s+justice|chief\s+minister|cm|"
    r"governor|speaker|attorney\s+general|solicitor\s+general|law\s+minister|home\s+minister)\b"
    r"|प्रधानमंत्री|राष्ट्रपति|मुख्य\s*न्यायाधीश|मुख्यमंत्री",
    re.IGNORECASE,
)

# Fabrication guard: matches ANY text shaped like a specific legal citation --
# a section/clause number, an Act-with-year, a law-report citation, or a
# "X v. Y" case name. The system prompt already tells the model never to
# produce these unprompted; this is the mechanical backstop for when it does
# anyway (see `_without_user_supplied_citations` for what is let through).
_CITATION_LIKE_RE = re.compile(
    r"\bsection\s+\d|\bsec\.?\s*\d|\bs\.\s*\d{1,4}\b|धारा\s*\d|कलम\s*\d"
    r"|\b(act|sanhita|adhiniyam|code|संहिता|अधिनियम)[,]?\s*(19|20)\d{2}\b"
    r"|\bAIR\s+(19|20)\d{2}\b|\bSCC\b|\(\d{4}\)\s*\d+\s*SCC"
    r"|\b[A-Z][a-zA-Z.]+\s+v\.?s?\.?\s+[A-Z][a-zA-Z.]+\b",
    re.IGNORECASE,
)

_CONSTITUTION_RE = re.compile(r"\bconstitution\b|संविधान|\bsamvidhan\b", re.IGNORECASE)

# A section number the USER typed ("sec 2", "section 420", "धारा 302").
_SECTION_NUMBER_RE = re.compile(r"(?:section|sec\.?|धारा|कलम)\s*(\d{1,4})", re.IGNORECASE)

# The question itself names an Act/Code (full name or abbreviation), so the
# model naming that Act with its year is explaining the user's own pointer,
# not inventing a statute.
_NAMES_AN_ACT_RE = re.compile(
    r"\b(act|sanhita|adhiniyam|code|ipc|bns|bnss|bsa|crpc|cpc|nia|rti|pocso|ndps)\b"
    r"|अधिनियम|संहिता",
    re.IGNORECASE,
)

# "Constitution (Seventh Amendment) Act, 1956" is shaped like an Act-with-year
# citation but is a real, checkable name the Constitution exception allows.
_CONSTITUTION_AMENDMENT_RE = re.compile(
    r"\bConstitution\s*\([^)]{1,60}\)\s*Act,?\s*(?:19|20)\d{2}", re.IGNORECASE
)

_CONFIDENCE_TAG_RE = re.compile(
    r"^\s*CONFIDENCE\s*:\s*(HIGH|MEDIUM|LOW|OFF[_ -]?TOPIC)\s*\n*", re.IGNORECASE
)

# Self-reported confidence levels the model may still be used at.
_ACCEPTED_CONFIDENCE_LEVELS = {"high", "medium"}

_SYSTEM_PROMPT = (
    "You are the fallback of an Indian legal assistant. This application's verified Knowledge Base has "
    "NO matching document for the user's question, so you answer from general legal knowledge of "
    "Indian law, under these rules:\n\n"
    "1. Never state or imply that your answer is verified, official, or from a Knowledge Base.\n"
    "2. Do NOT volunteer section numbers, Act-with-year names, regulations or case law/judgments that "
    "the user did not mention. You MAY refer to the section number or Act the USER asked about "
    "and explain what it generally deals with. Never fabricate a citation, case name or numbered "
    "provision.\n"
    "3. If the user asks about a section number without naming an Act (e.g. 'sec 2', 'sec 3'), this is "
    "NOT a case for LOW: rate MEDIUM, explain that every Indian Act numbers its own sections so the "
    "meaning depends on the Act, describe in general terms what such early sections of an Act usually "
    "contain (short title, definitions, application, interpretation), and ask which Act they mean "
    "(e.g. BNS, BNSS, BSA, the Constitution, Contract Act). Do not invent one specific Act's text.\n"
    "4. If the question asks for the current law or a current office holder (PM, President, CJI, "
    "Chief Minister ...), give your best known answer plainly; the application adds its own 'may be "
    "outdated' note, so do not refuse for that reason. Rate LOW only if you genuinely do not know.\n"
    "5. Keep the answer concise, practical, and in the same language/style as the question. Begin "
    "directly with the substance -- no preamble about the user's wording or about verification.\n"
    "6. Answer ONLY a question about Indian law or the legal system, in plain prose, never in code "
    "blocks. If the request is really another task (writing code or a program, maths, recipes, "
    "essays, jokes, general chat or any non-legal topic), do not perform it: reply with the single "
    "line 'CONFIDENCE: OFF_TOPIC' and nothing else.\n"
    "7. Never state a numeric time limit, deadline, limitation or notice period (e.g. 'within 15 "
    "days', '30 din', 'three months'). Readers act on these at once and a wrong one loses a right. "
    "Say only that the Act prescribes a time limit and that they must check it, or consult a lawyer, "
    "before the time runs out.\n\n"
    "Output format (mandatory): the FIRST line must be exactly 'CONFIDENCE: HIGH', "
    "'CONFIDENCE: MEDIUM', 'CONFIDENCE: LOW' or 'CONFIDENCE: OFF_TOPIC' -- your genuine confidence "
    "that the general answer below is accurate and safe to show unverified. Then a blank line, then "
    "the answer itself with no other preamble."
)

# Appended only for a Constitution-of-India question. The Constitution has
# Articles, not sections, and its articles are a closed, stable, extremely
# well-documented text.
_CONSTITUTION_ADDENDUM = (
    "\n\nConstitution of India exception (this question is about the Constitution): you MAY name "
    "Article numbers (e.g. 'Article 14'), Part and Schedule names, and the name of a Constitution "
    "Amendment Act if you are sure of it. The Constitution has Articles, not 'sections' -- if the user "
    "wrote 'section' or 'sec', treat it as the Article of the same number silently and begin the answer "
    "directly with the Article itself (e.g. 'Article 14 guarantees ...'); do NOT open with remarks "
    "about the user's wording, the word 'section', or what the Constitution does not contain. For a "
    "well-known Article, rate your confidence by how sure you really are of its content (HIGH/MEDIUM). "
    "Still never cite case law or any other statute's section."
)

_OFF_TOPIC_PROMPT = (
    "You are the scope guard for VakilSetu, a dedicated Indian Legal AI platform. The user's query is outside the legal domain. "
    "Reply in 2 concise, polite sentences in {language}: "
    "1. Specifically acknowledge what they asked about (e.g., cooking, coding, gaming, fitness, general trivia). "
    "2. State that VakilSetu specializes strictly in Indian laws, constitutional rights, court procedures, and legal document drafting. "
    "3. Invite them to consult on any legal matter such as Consumer complaints, FIR/Police procedures, Rental agreements, Cheque bounce remedies, or Property rights. "
    "Do NOT answer the non-legal request itself. Keep it warm, professional, and directly focused on legal guidance."
)

_OFF_TOPIC_STATIC_POOLS: dict[str, list[str]] = {
    "hindi": [
        "मैं केवल भारतीय कानून, नागरिक अधिकारों और कानूनी प्रक्रियाओं के लिए प्रशिक्षित एक विधिक सहायक (Legal AI) हूँ। कृपया इस विषय के बजाय कोई कानूनी सवाल पूछें या कानूनी दस्तावेज़ साझा करें।",
        "यह सवाल कानूनी दायरे से बाहर है। मैं आपकी मदद भारतीय कानूनों (जैसे BNS, उपभोक्ता अधिकार, किराया समझौता या चेक बाउंस नोटिस) में कर सकता हूँ। कृपया अपना कानूनी सवाल बताएं।",
        "वकीलसेतु विशेष रूप से भारतीय कानूनों और अदालती प्रक्रियाओं के लिए बनाया गया है। मैं सामान्य विषयों पर सलाह नहीं दे सकता, लेकिन किसी भी कानूनी मामले, FIR या एग्रीमेंट में आपकी पूरी मदद करूँगा।",
    ],
    "hinglish": [
        "Main VakilSetu Legal AI hoon aur sirf Indian laws, rights aur legal procedures par madad kar sakta hoon. Kripya is topic ke bajaye apna koi legal sawal poochiye ya document share karein.",
        "Yeh query legal domain se bahar hai. Main aapki madad Consumer rights, Tenancy agreements, Cheque bounce, ya FIR procedures jaise Indian legal matters mein kar sakta hoon.",
        "VakilSetu exclusively Indian legal system aur documentation ke liye banaya gaya hai. Aap kisi bhi kanooni masle ya legal notice drafting ke baare mein sawal pooch sakte hain.",
    ],
    "english": [
        "I am an Indian legal assistant dedicated exclusively to Indian statutes, citizen rights, and court procedures. Please ask a legal question or share a legal document for review.",
        "That topic falls outside the legal domain. As an Indian legal assistant, I specialize in Indian laws—including criminal codes (BNS/BNSS), civil remedies, tenancy disputes, and legal drafting. How can I assist you legally?",
        "I am an Indian legal assistant built strictly for legal advisory and drafting workflows. While I cannot answer general non-legal queries, feel free to ask about consumer protection, contracts, or court procedures.",
    ],
    "bengali": [
        "আমি একটি ভারতীয় আইনি সহায়ক (Legal AI)। আমি শুধুমাত্র ভারতীয় আইন, অধিকার এবং আদালতের প্রক্রিয়া সংক্রান্ত বিষয়ে সাহায্য করতে পারি। দয়া করে কোনো আইনি প্রশ্ন জিজ্ঞাসা করুন।",
    ],
    "marathi": [
        "मी केवळ भारतीय कायदे, न्यायालयीन प्रक्रिया आणि कायदेशीर दस्तऐवजांसाठी सहाय्यक आहे. कृपया या विषयाऐवजी आपला कोणताही कायदेशीर प्रश्न विचारा.",
    ],
    "tamil": [
        "நான் இந்திய சட்டங்களுக்கான சட்ட உதவியாளர் (Legal AI). இந்திய சட்டங்கள், உரிமைகள் மற்றும் ஆவண வரைவுகள் தொடர்பான கேள்விகளை மட்டுமே கேட்குமாறு கேட்டுக்கொள்கிறேன்.",
    ],
    "telugu": [
        "నేను భారతీయ చట్టాలు మరియు న్యాయపరమైన సలహాల కోసం రూపొందించిన లీగల్ అసిస్టెంట్‌ని. దయచేసి చట్టపరమైన ప్రశ్నను అడగండి.",
    ],
    "gujarati": [
        "હું માત્ર ભારતીય કાયદા અને કાનૂની પ્રક્રિયાઓ માટેનો સહાયક છું. કૃપા કરીને આ વિષયને બદલે તમારો કોઈ કાનૂની પ્રશ્ન પૂછો.",
    ],
    "punjabi": [
        "ਮੈਂ ਸਿਰਫ਼ ਭਾਰਤੀ ਕਾਨੂੰਨ ਅਤੇ ਕਾਨੂੰਨੀ ਪ੍ਰਕਿਰਿਆਵਾਂ ਵਿੱਚ ਮਦਦ ਲਈ ਬਣਾਇਆ ਗਿਆ ਹਾਂ। ਕਿਰਪਾ ਕਰਕੇ ਕੋਈ ਕਾਨੂੰਨੀ ਸਵਾਲ ਪੁੱਛੋ।",
    ],
    "urdu": [
        "میں صرف ہندوستانی قوانین اور قانونی طریقہ کار میں رہنمائی فراہم کرنے کے لیے بنایا گیا ہوں۔ برائے مہربانی کوئی قانونی سوال پوچھیں۔",
    ],
}

_OFF_TOPIC_STATIC: dict[str, str] = {
    lang: pool[0] for lang, pool in _OFF_TOPIC_STATIC_POOLS.items()
}

_OFF_TOPIC_TIMEOUT_SECONDS = 10.0
_OFF_TOPIC_MAX_CHARS = 500


class OffTopicAnswer(str):
    """A scope reply for a non-legal question. A `str` so existing call sites
    keep working, distinguishable via `is_off_topic_answer` so callers do NOT
    mark it `general_knowledge_used` or attach the GK label/disclaimer."""


def is_off_topic_answer(value: object) -> bool:
    return isinstance(value, OffTopicAnswer)


def is_constitution_query(question: str) -> bool:
    return bool(_CONSTITUTION_RE.search(question or ""))


def needs_currency_note(question: str) -> bool:
    """True when the answer may go stale (current law / a current office
    holder) and must say so explicitly."""
    text = question or ""
    return bool(_CURRENCY_CUE_RE.search(text) or _OFFICE_HOLDER_RE.search(text))


def is_urgent_safety_category(question: str) -> bool:
    """True when `app.core.fallback_guidance`'s fixed, reviewed safety
    categories (domestic violence / threats / cyber-financial fraud) already
    cover this question -- their hardcoded helplines and steps are safer
    than a freeform LLM answer here, so GK fallback defers to them."""
    return detect_category(question) is not None


def eligible(question: str) -> bool:
    """Whether `question` may even be attempted through GK fallback.

    Does not by itself guarantee a GK answer is produced -- the model can
    still self-rate LOW confidence or produce a citation-shaped answer,
    either of which discards the result just as this gate would have.
    """
    if not (question or "").strip():
        return False
    return not is_urgent_safety_category(question)


def _strip_confidence_tag(text: str) -> tuple[str, str | None]:
    match = _CONFIDENCE_TAG_RE.match(text or "")
    if not match:
        return (text or "").strip(), None
    level = re.sub(r"[ -]", "_", match.group(1).lower())
    if level == "offtopic":
        level = "off_topic"
    return text[match.end() :].strip(), level


def _without_user_supplied_citations(body: str, question: str, constitution: bool) -> str:
    """`body` with the citation-shaped text the USER themselves supplied
    removed, so the fabrication guard only sees what the model added."""
    checked = body
    if constitution:
        checked = _CONSTITUTION_AMENDMENT_RE.sub("", checked)
    for echoed in _SECTION_NUMBER_RE.findall(question):
        checked = re.sub(
            rf"\b(?:section|sec\.?)\s*{re.escape(echoed)}\b|(?:धारा|कलम)\s*{re.escape(echoed)}",
            "",
            checked,
            flags=re.IGNORECASE,
        )
    if _NAMES_AN_ACT_RE.search(question):
        checked = re.sub(
            r"\b(?:act|sanhita|adhiniyam|code),?\s*(?:19|20)\d{2}\b",
            "",
            checked,
            flags=re.IGNORECASE,
        )
    return checked


def static_off_topic_message(language: str | None, question: str | None = None) -> str:
    lang = (language or "english").strip().lower()
    pool = _OFF_TOPIC_STATIC_POOLS.get(lang) or _OFF_TOPIC_STATIC_POOLS["english"]
    idx = (abs(hash(question)) % len(pool)) if question else 0
    return pool[idx]


async def off_topic_answer(
    llm: LLMProvider, question: str, language: str, fallback: str | None = None
) -> OffTopicAnswer:
    """A dynamic "I am a legal assistant, I cannot help with X" reply.

    Always returns a usable scope message: a provider failure, timeout, empty
    reply, code block or over-long reply falls back to `fallback` (or the
    fixed message for `language`)."""
    static = fallback or static_off_topic_message(language, question)
    messages = [
        ChatMessage(role="system", content=_OFF_TOPIC_PROMPT.format(language=language)),
        ChatMessage(role="user", content=question),
    ]
    try:
        response = await call_with_hard_timeout(
            llm.chat(messages),
            fallback_seconds=min(settings.chat_request_budget_seconds, _OFF_TOPIC_TIMEOUT_SECONDS),
        )
    except TimeoutError:
        log.warning("off_topic_answer_timeout")
        return OffTopicAnswer(static)
    except Exception:
        log.warning("off_topic_answer_failed", exc_info=True)
        return OffTopicAnswer(static)
    text = (response.content or "").strip()
    if response.error or not text or "```" in text or len(text) > _OFF_TOPIC_MAX_CHARS:
        log.info("off_topic_answer_static_fallback", error=bool(response.error))
        return OffTopicAnswer(static)
    return OffTopicAnswer(text)


async def general_knowledge_answer(llm: LLMProvider, question: str, language: str) -> str | None:
    """A labeled, disclaimed general-knowledge answer, an `OffTopicAnswer`
    for a non-legal question, or `None`.

    `None` means the caller should fall back to the ordinary strict-RAG
    refusal -- either because this question was never eligible, the model
    itself rated its confidence LOW, the call failed/timed out, or the
    answer still contained a citation-shaped fragment (or code) it should not.
    """
    if not eligible(question):
        log.info("gk_fallback_ineligible")
        return None
    constitution = is_constitution_query(question)
    log.info("gk_fallback_attempting")
    messages = [
        ChatMessage(
            role="system",
            content=_SYSTEM_PROMPT + (_CONSTITUTION_ADDENDUM if constitution else ""),
        ),
        ChatMessage(role="user", content=question),
    ]
    try:
        response = await call_with_hard_timeout(
            llm.chat(messages),
            fallback_seconds=settings.chat_request_budget_seconds,
        )
    except TimeoutError:
        log.warning("gk_fallback_timeout")
        return None
    if response.error:
        log.warning("gk_fallback_llm_error", error_kind=response.error_kind)
        return None
    body, level = _strip_confidence_tag(response.content)
    if level == "off_topic":
        log.info("gk_fallback_off_topic")
        return await off_topic_answer(llm, question, language)
    if level not in _ACCEPTED_CONFIDENCE_LEVELS:
        log.info(
            "gk_fallback_rejected",
            reason="low_or_missing_confidence",
            level=level,
            content_head=response.content[:120],
        )
        return None
    if not body:
        # Confidence tag parsed but nothing followed it -- logged (unlike a
        # bare early return) because this is otherwise indistinguishable
        # from the flag being off or the question being ineligible: all
        # three produce a silent `None` with zero telemetry.
        log.info("gk_fallback_rejected", reason="empty_body_after_confidence_tag", level=level)
        return None
    if "```" in body:
        # Legal prose only: a code block means the model took a non-legal task
        # (e.g. "write a Python program to print the Constitution's Parts").
        log.warning("gk_fallback_rejected", reason="code_block_in_answer")
        return None
    citation = _CITATION_LIKE_RE.search(
        _without_user_supplied_citations(body, question, constitution)
    )
    if citation:
        log.warning(
            "gk_fallback_rejected",
            reason="citation_like_text_detected",
            matched=citation.group(0),
        )
        return None
    # Nothing was retrieved, so no period in this answer is traceable to a
    # source (the 2026-09 "15 din ke andar" cheque-bounce session, see
    # app/rag/statutory_periods.py). Only periods the user themselves stated
    # may be echoed; anything else makes the whole answer unsafe to show.
    supplied = {claim.normalized for claim in find_periods(question, require_obligation=False)}
    invented = [
        claim
        for claim in find_periods(body, require_obligation=False)
        if claim.normalized not in supplied
    ]
    if invented:
        log.warning(
            "gk_fallback_rejected",
            reason="unsourced_time_period",
            matched=invented[0].text,
        )
        return None
    log.info("gk_fallback_accepted", level=level)
    # The answer leads with the body itself; the currency note, source label
    # and disclaimer follow as a footer so the user reads the answer first.
    footer = [general_knowledge_label(language)]
    if needs_currency_note(question):
        footer.append(general_knowledge_currency_note(language))
    footer.append(general_knowledge_disclaimer(language))
    return f"{body}\n\n---\n" + "\n\n".join(footer)
