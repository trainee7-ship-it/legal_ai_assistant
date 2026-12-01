"""Questions about facts the user stated earlier in this conversation.

"Correct the deposit to 45,000 -- how much is still unpaid?" is answered by the
transcript, not by the knowledge base. Routed to retrieval it was refused as
off-topic or as "no verified document". Anything that asks what the law says or
what to do next is deliberately left to the normal legal routes.
"""

import re
from typing import Any

_LEGAL_INFORMATION_CUE = re.compile(
    r"\b(?:law|laws|legal|kanoon|kanooni|section|act|rights?|procedure|court|fir|police|complaint|"
    r"notice|draft|how\s+(?:do|can|should|to)|what\s+(?:should|can)\s+i|can\s+i|should\s+i|"
    r"kaise|kya\s+(?:karu|kru|karun|karoon|karna|krna)|mil\s+sakt\w*|claim\s+kar)\b"
    r"|कानून|धारा|अधिनियम|अधिकार|प्रक्रिया|अदालत|न्यायालय|पुलिस|शिकायत|नोटिस|मसौदा|कैसे|"
    r"क्या\s+कर(?:ूँ|ूं|ें|ना)|मिल\s+सकत",
    re.IGNORECASE,
)
_RECAP = re.compile(
    r"\b(?:facts?|details)\b[^.?!]{0,40}\b(?:list|summari[sz]e|recap|repeat|batao|bataiye|dikhao)\b"
    r"|\b(?:list|summari[sz]e|recap|repeat)\b[^.?!]{0,30}\b(?:the|my)\s+facts\b"
    r"|तथ्य[^।?!]{0,40}(?:सूची|बताइए|बताएं|बताओ|दोहरा)",
    re.IGNORECASE,
)
_LEDGER = re.compile(
    r"\b(?:kitn[ai]|kitne|how\s+much|calculat\w*|hisaa?b|balance|unpaid|outstanding|pending|"
    r"baa?ki|correction)\b|कितन|हिसाब|बाकी|बकाया|सुधार",
    re.IGNORECASE,
)
_OWN = re.compile(
    r"\b(?:my|i|me|mera|meri|mere|maine|mujhe|humara|hamara)\b|मेर[ाीे]|मैंने|मुझे|हमार",
    re.IGNORECASE,
)
_AMOUNT = re.compile(r"(?:₹|\brs\.?|\binr|रुपये|रु\.)\s*\d|\d[\d,]{2,}", re.IGNORECASE)


def is_own_facts_request(text: str, memory: dict[str, Any]) -> bool:
    if _LEGAL_INFORMATION_CUE.search(text):
        return False
    if _RECAP.search(text):
        return True
    if not (_LEDGER.search(text) and _OWN.search(text)):
        return False
    messages = memory.get("messages") or []
    # An amount the user themselves stated earlier is what makes this a question
    # about their own figures rather than a general one.
    return any(
        message.get("role") == "user"
        and message.get("content") != text
        and _AMOUNT.search(str(message.get("content", "")))
        for message in messages
    )
