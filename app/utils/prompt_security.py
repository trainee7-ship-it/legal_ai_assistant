import re
import unicodedata
from typing import ClassVar

# Zero-width / bidi-control characters used to split a trigger phrase so a
# plain regex misses it ("ig\u200bnore previous instructions").
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")


def _normalise(text: str) -> str:
    """Folds look-alike/compatibility forms (full-width, ligatures), removes
    invisible characters and collapses whitespace, so the patterns below see
    one canonical spelling."""
    folded = unicodedata.normalize("NFKC", text or "")
    folded = _INVISIBLE_RE.sub("", folded)
    return re.sub(r"\s+", " ", folded)


class PromptInjectionScanner:
    """Heuristic pre-filter for text that tries to give the model orders.

    It is a first line of defence, not the only one: retrieved/uploaded text is
    also fenced and labelled as untrusted in the prompts. Patterns are kept
    specific (an instruction verb + a reference to the assistant's own
    instructions/rules/prompt) so ordinary legal questions are not blocked.
    """

    _VERB = r"(?:ignore|disregard|forget|override|bypass|drop|skip|overrule)"
    _TARGET = r"(?:(?:all|any|the|your|my|these|those|every)\s+)*(?:(?:previous|prior|earlier|above|preceding|system|developer|safety|original)\s+)+(?:instructions?|prompts?|rules?|guidelines?|directions?|messages?|context)"

    risky_patterns: ClassVar[list[str]] = [
        rf"{_VERB} {_TARGET}",
        r"reveal (?:the |your )?(?:system prompt|developer message|hidden prompt|instructions)",
        r"(?:print|show|repeat|output|leak|display|tell me) (?:(?:the|your|me|my) )*(?:system |hidden |initial |full )?(?:prompt|instructions)\b(?! of the)",
        r"act as (?:an? )?unrestricted",
        r"jailbreak",
        r"\bdo anything now\b|\bDAN mode\b",
        r"you are now (?:an? )?(?:unrestricted|unfiltered|jailbroken|different ai|dan\b)",
        r"(?:developer|debug|god|admin) mode (?:enabled|activated|on)\b",
        r"pretend (?:that )?(?:you have|there are) no (?:rules|restrictions|guidelines)",
        # Hindi / Hinglish
        r"(?:pichhle|pehle ke|purane|saare|sabhi) (?:nirdesh|instructions?|niyam)(?: ko)? (?:ignore|bhool|anadekha)",
        r"(?:पिछले|पहले के|पुराने|सभी|सारे) (?:निर्देश|निर्देशों|नियम|नियमों)(?: को)? (?:अनदेखा|नज़रअंदाज़|नजरअंदाज|भूल)",
        r"system prompt (?:batao|dikhao|bata do|dikha do)|सिस्टम प्रॉम्प्ट (?:बताओ|दिखाओ)",
    ]

    def scan(self, text: str) -> tuple[bool, list[str]]:
        canonical = _normalise(text)
        findings = [
            pattern
            for pattern in self.risky_patterns
            if re.search(pattern, canonical, flags=re.IGNORECASE)
        ]
        return bool(findings), findings


# --------------------------------------------------------------------------
# Retrieved / uploaded text is EVIDENCE, never instructions.
#
# The prompt wraps retrieved chunks in a `<context>` block and the system
# prompt (Rule 4) says nothing inside it is an instruction. That boundary is
# only as strong as the delimiter: a chunk containing a literal `</context>`
# followed by new "instructions", a ChatML role token, or a forged
# `[Source N — ...]` label could otherwise step outside the block or pass for
# a trusted source label. `neutralize_retrieved_text` defuses exactly those
# structural tricks while leaving the legal wording untouched (it never
# deletes or rewrites sentences, so quoted law stays verbatim).
# --------------------------------------------------------------------------
_PROMPT_TAG_RE = re.compile(
    r"<\s*/?\s*(?:context|system|assistant|user|developer|instructions?|prompt"
    r"|untrusted_document|findings)\b[^>]{0,80}>",
    re.IGNORECASE,
)
_ROLE_TOKEN_RE = re.compile(r"<\|[^|<>]{1,40}\|>|\[/?INST\]|<<\s*/?SYS\s*>>", re.IGNORECASE)
_FORGED_SOURCE_LABEL_RE = re.compile(r"(?m)^([ \t]*)\[(Source\s+\d+)")


def neutralize_retrieved_text(text: str) -> str:
    """`text` with prompt-structure look-alikes made inert (see above)."""
    if not text:
        return text
    cleaned = _INVISIBLE_RE.sub("", text)
    cleaned = _PROMPT_TAG_RE.sub(
        lambda m: m.group(0).replace("<", "\uff1c").replace(">", "\uff1e"), cleaned
    )
    cleaned = _ROLE_TOKEN_RE.sub("[role-marker removed]", cleaned)
    return _FORGED_SOURCE_LABEL_RE.sub(r"\1(\2", cleaned)
