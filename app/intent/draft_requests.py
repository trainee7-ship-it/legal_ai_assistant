"""Shared distinction between negated drafting mentions and positive requests."""

import re

_NEGATED_DRAFT_REFERENCE = re.compile(
    r"\b(?:without|bina)\s+(?:(?:a|any|the|complaint|notice|legal)\s+){0,3}draft(?:ing|s)?\b"
    r"|\b(?:do\s+not|don't|dont)\s+draft\b"
    r"|\bdraft\s+(?:mat|nahi|nahin)\s+(?:karo|karna|banao|banana)\b"
    r"|(?:बिना\s+(?:मसौदा|ड्राफ्ट)|(?:मसौदा|ड्राफ्ट)\s+(?:मत|नहीं)\s+(?:बनाओ|बनाना|करो))",
    re.IGNORECASE,
)


def affirmative_draft_message(message: str) -> str:
    """Ignore negated mentions while retaining any separate positive request."""
    return _NEGATED_DRAFT_REFERENCE.sub(" ", message or "")
