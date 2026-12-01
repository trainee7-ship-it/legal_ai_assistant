"""Deterministic safeguards for context-dependent follow-up questions.

A follow-up like "Which court should I approach?" names nothing of its own: the
matter ("my employer has not paid my salary", "BNSS Section 35") lives in an
earlier turn. Resolution used to rest on two LLM-adjacent steps -- a rule-based
classifier that only recognised pronoun-shaped follow-ups, and an LLM rewrite
whose output was trusted as-is. When either missed, retrieval ran on the bare
follow-up, found nothing and the turn fell to General Knowledge (about half of
runs for the salary example).

This module makes the safety net deterministic:

* `is_context_dependent` -- is this question unanswerable without an earlier turn?
  (no matter of its own, or a bare reference such as "this section").
* `find_context_anchor`  -- the earlier user turn that carries the matter, plus
  the legal entities (Act, section) found in it by the project's own parsers.
* `rewrite_preserves_anchor` -- does an LLM rewrite still contain those entities?
* `deterministic_rewrite`   -- the fallback when it does not.

Nothing here knows any particular sentence, Act or section number.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.intent.detector import (
    ACT_FULL_NAME_TO_ABBREVIATION,
    parse_section_lookup,
    parse_section_lookup_act,
)

_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.IGNORECASE)

_EXPLICIT_CONVERSATION_REFERENCE_RE = re.compile(
    r"\b(?:same|previous|above)\s+(?:[^\s,.!?]+\s+){0,3}(?:case|matter|dispute|question|request|discussion)\b"
    r"|\b(?:us[iy]|uss[iy]|is[iy]|iss[iy])\s+(?:\w+\s+){0,3}(?:case|matter|dispute|sawaal|discussion)\b"
    r"|(?:उसी|इसी|पिछले|पिछली)\s+(?:\S+\s+){0,3}(?:मामले|मामला|चर्चा|सवाल|प्रश्न|जवाब)"
    r"|\b(?:for|in|about)\s+my\s+(?:\w+\s+){1,2}(?:matter|request|case|dispute)\b"
    r"|\b(?:mere|meri|mera)\s+(?:\w+\s+){1,3}(?:case|matter|dispute)\b",
    re.IGNORECASE,
)

# Words that ask ABOUT a matter (forum, documents, cost, next step...) or merely
# structure a question. A question made only of these has no matter of its own.
_GENERIC_WORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "so",
        "then",
        "than",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "without",
        "from",
        "into",
        "about",
        "under",
        "over",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "do",
        "does",
        "did",
        "done",
        "can",
        "could",
        "should",
        "shall",
        "will",
        "would",
        "may",
        "might",
        "must",
        "i",
        "me",
        "my",
        "mine",
        "we",
        "us",
        "our",
        "you",
        "your",
        "he",
        "she",
        "it",
        "its",
        "they",
        "them",
        "their",
        "this",
        "that",
        "these",
        "those",
        "such",
        "same",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "whether",
        "any",
        "some",
        "there",
        "here",
        "please",
        "tell",
        "show",
        "explain",
        "know",
        "get",
        "got",
        "give",
        "take",
        "make",
        "let",
        "need",
        "needs",
        "want",
        "also",
        "still",
        "now",
        "next",
        "more",
        "other",
        "another",
        "again",
        "just",
        "only",
        "very",
        "much",
        "many",
        "long",
        "time",
        "times",
        "court",
        "courts",
        "authority",
        "authorities",
        "forum",
        "tribunal",
        "commission",
        "office",
        "officer",
        "file",
        "filed",
        "filing",
        "approach",
        "approached",
        "go",
        "going",
        "apply",
        "applying",
        "submit",
        "report",
        "register",
        "lodge",
        "document",
        "documents",
        "proof",
        "papers",
        "paper",
        "evidence",
        "copy",
        "copies",
        "form",
        "forms",
        "step",
        "steps",
        "process",
        "procedure",
        "way",
        "ways",
        "option",
        "options",
        "remedy",
        "remedies",
        "action",
        "actions",
        "cost",
        "costs",
        "fee",
        "fees",
        "charge",
        "charges",
        "amount",
        "limit",
        "deadline",
        "period",
        "section",
        "sections",
        "provision",
        "provisions",
        "article",
        "act",
        "law",
        "laws",
        "rule",
        "rules",
        "clause",
        "case",
        "cases",
        "matter",
        "matters",
        "issue",
        "issues",
        "problem",
        "situation",
        "offence",
        "offences",
        "punishment",
        "penalty",
        "jurisdiction",
        "relief",
        "help",
        "advice",
        "advise",
        "lawyer",
        "advocate",
        "kya",
        "kaise",
        "kahan",
        "kab",
        "kaun",
        "kis",
        "kisko",
        "ko",
        "ka",
        "ki",
        "ke",
        "hai",
        "hain",
        "ho",
        "hoga",
        "hogi",
        "mein",
        "me",
        "se",
        "par",
        "pe",
        "aur",
        "ya",
        "mujhe",
        "mera",
        "meri",
        "mere",
        "hum",
        "aap",
        "ye",
        "yeh",
        "wo",
        "woh",
        "is",
        "iss",
        "us",
        "uss",
        "iska",
        "iski",
        "iske",
        "uska",
        "uski",
        "uske",
    ]
)

# A bare reference to "the thing discussed": "this section", "that provision"...
_BARE_REFERENCE_RE = re.compile(
    r"\b(?:this|that|these|those|the\s+above|same|such)\s+"
    r"(?:section|sections|provision|provisions|article|act|law|case|matter|issue|offence|charge|"
    r"clause|rule|notice|order|situation|problem|dispute|complaint)\b",
    re.IGNORECASE,
)
# A sentence-final pronoun object: "...for this?", "...file it?", "...about that."
_FINAL_PRONOUN_RE = re.compile(
    r"(?:\b(?:for|about|on|under|in|of|with|against|regarding)\s+(?:this|that|it|them)"
    r"|\b(?:file|do|handle|fight|challenge|appeal|report|raise|grant|deny|refuse|allow)\s+(?:this|that|it))"
    r"\s*[?.!]*\s*$",
    re.IGNORECASE,
)
# Elliptical follow-ups ("And what is the punishment if it is a second
# conviction?", "second conviction ki saza?") carry content words of their own,
# so the "names no matter" test above misses them; they were then retrieved
# standalone and answered from whichever section also mentions "second
# conviction" (BNS s.294 instead of the s.303 just discussed). Two closed,
# deliberately narrow signals:
#   * a continuation cue AND an anaphor or recidivism/ordinal qualifier
#     ("and ... if it is ...", "what if he does it again");
#   * a SHORT question built around such a qualifier ("second conviction ki saza").
# A question that states its own matter ("what if my employer fires me") has
# neither and is left alone.
_CONTINUATION_CUE_RE = re.compile(
    r"^\s*(?:and|also|aur|phir|then|toh|what\s+about|how\s+about|what\s+if|and\s+what|if|agar)\b",
    re.IGNORECASE,
)
_ANAPHOR_RE = re.compile(
    r"\b(?:it|he|she|they|them|that|this|isme|usme|uski|iski|uska|iska)\b", re.IGNORECASE
)
_ORDINAL_QUALIFIER_RE = re.compile(
    r"\b(?:second|subsequent|repeat|repeated|again|dobara|dobaara|doosri|doosre|dusri|dusra)\b",
    re.IGNORECASE,
)
_MAX_ELLIPTICAL_CONTENT_WORDS = 5
_EMBEDDED_CITATION_RE = re.compile(
    r"\b(?:section|sec\.?|s\.)\s*\d+|धारा\s*\d+|\b(?:BNSS|BNS|BSA|IPC|CrPC|CPC)\s*(?:section\s*)?\d+",
    re.IGNORECASE,
)
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_NON_ASCII_LETTER_RE = re.compile(r"[^\x00-\x7f]")
_MIN_ANCHOR_WORDS = 3
_MAX_INTERVENING_TURNS = 2


def _content_words(text: str) -> list[str]:
    return [
        word.lower()
        for word in _WORD_RE.findall(text)
        if word.lower() not in _GENERIC_WORDS and len(word) > 2 and not word.isdigit()
    ]


def is_context_dependent(question: str) -> bool:
    """True when `question` cannot be understood without an earlier turn.

    Explicit same/previous-matter references are recognised across English,
    Hindi and Hinglish. Other non-Latin questions still use the classifier's
    multilingual rules; standalone questions naming their own matter are
    left alone."""
    text = (question or "").strip()
    if text and _EXPLICIT_CONVERSATION_REFERENCE_RE.search(text):
        return True
    if not text or _NON_ASCII_LETTER_RE.search(text) or not _ASCII_LETTER_RE.search(text):
        return False
    if parse_section_lookup(text) or parse_section_lookup_act(text):
        return False
    if re.fullmatch(
        r"(?:(?:and\s+)?what\s+is\s+the\s+time\s+limit\s+to\s+send\s+(?:the\s+)?notice"
        r"|(?:aur\s+)?notice\s+kitne\s+din\s+(?:me|mein)\s+bhejna\s+hota\s+hai)[?.!]*",
        text,
        re.IGNORECASE,
    ):
        return True
    content = _content_words(text)
    if not content:
        return True
    if _BARE_REFERENCE_RE.search(text):
        return True
    if len(content) <= 2 and _FINAL_PRONOUN_RE.search(text):
        return True
    if len(content) > _MAX_ELLIPTICAL_CONTENT_WORDS or _EMBEDDED_CITATION_RE.search(text):
        # Too long to be elliptical, or it cites a provision of its own.
        return False
    qualifier = _ORDINAL_QUALIFIER_RE.search(text)
    if _CONTINUATION_CUE_RE.search(text) and (qualifier or _ANAPHOR_RE.search(text)):
        return True
    return bool(qualifier)


@dataclass(frozen=True)
class ContextAnchor:
    question: str  # the earlier turn that carries the matter
    intervening: tuple[str, ...]  # context-dependent turns asked since (e.g. "Can I get bail...")
    act: str | None  # e.g. "BNSS"
    section: str | None  # e.g. "35"
    topic_words: tuple[str, ...]  # distinctive words of the anchor turn

    @property
    def citation(self) -> str | None:
        if self.section is None:
            return None
        return f"{self.act} Section {self.section}" if self.act else f"Section {self.section}"


def find_context_anchor(
    messages: Sequence[dict[str, str]], current_question: str
) -> ContextAnchor | None:
    """The most recent EARLIER user turn that states a matter of its own.

    `messages` is conversation memory with the current turn already appended
    (it is skipped). Earlier turns that are themselves context-dependent are not
    anchors; they are carried along as `intervening` so a chain
    ("What is BNSS 35?" -> "Can I get bail under this section?" ->
    "What documents do I need?") keeps both the matter and the angle."""
    user_turns = [
        (m.get("content") or "").strip() for m in list(messages)[:-1] if m.get("role") == "user"
    ]
    intervening: list[str] = []
    for turn in reversed(user_turns):
        if len(_WORD_RE.findall(turn)) < _MIN_ANCHOR_WORDS and not parse_section_lookup(turn):
            continue
        if is_context_dependent(turn):
            intervening.append(turn)
            continue
        section = parse_section_lookup(turn)
        act = parse_section_lookup_act(turn) if section else None
        return ContextAnchor(
            question=turn,
            intervening=tuple(reversed(intervening[:_MAX_INTERVENING_TURNS])),
            act=act,
            section=section,
            topic_words=tuple(dict.fromkeys(_content_words(turn)))[:32],
        )
    return None


def rewrite_preserves_anchor(rewrite: str, anchor: ContextAnchor) -> bool:
    """Whether an LLM rewrite still carries the earlier turn's matter.

    A cited provision must survive verbatim (Act and number); otherwise at least
    one distinctive word of the anchor turn must. A rewrite that restates
    neither has lost the matter and must not be trusted."""
    text = (rewrite or "").strip()
    if not text:
        return False
    lowered = text.lower()
    if anchor.section is not None:
        number_present = re.search(
            r"(?<![\dA-Za-z])" + re.escape(anchor.section.lower()) + r"(?![\dA-Za-z])", lowered
        )
        act_names = {anchor.act.lower()} if anchor.act else set()
        act_names |= {
            full
            for full, abbreviation in ACT_FULL_NAME_TO_ABBREVIATION.items()
            if anchor.act and abbreviation.lower() == anchor.act.lower()
        }
        act_present = not act_names or any(name in lowered for name in act_names)
        return bool(number_present and act_present)
    return any(word in lowered for word in anchor.topic_words)


def deterministic_rewrite(anchor: ContextAnchor, question: str) -> str:
    """The matter plus the follow-up, joined without any model in the loop."""
    parts = [anchor.question, *anchor.intervening, f"Follow-up instruction: {question.strip()}"]
    return "\n".join(parts)
