"""Trace and prevent accidental substantive loss during document presentation."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.drafting.quality_policy import PUBLIC_LABELS, canonical_text

_PROTECTED_CONTRACT_HEADINGS = frozenset(
    {"Recitals", "Terms and Conditions", "Term and Termination", "Governing Law and Jurisdiction"}
)
_PLACEHOLDER = re.compile(r"_{3,}|\[(?:●|x{2,})\]|\b(?:tbd|lorem ipsum)\b", re.IGNORECASE)


@dataclass(frozen=True)
class SemanticLossResult:
    sections: dict[str, str]
    restored_paragraphs: int
    before_words: int
    after_words: int


def section_word_count(sections: dict[str, str]) -> int:
    return sum(len(text.split()) for text in sections.values())


def _paragraphs(text: str) -> list[str]:
    return [item.strip() for item in re.split(r"\n\s*\n|\n(?=\d+[.)]\s)", text) if item.strip()]


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", canonical_text(text)))


def _already_represented(paragraph: str, output: str) -> bool:
    normalized = canonical_text(paragraph)
    if normalized and normalized in canonical_text(output):
        return True
    source = _tokens(paragraph)
    if not source:
        return True
    for candidate in _paragraphs(output):
        target = _tokens(candidate)
        union = source | target
        if union and len(source & target) / len(union) >= 0.72:
            return True
    return False


def preserve_cleaned_agreement_content(
    before: dict[str, str], after: dict[str, str], *, loss_threshold: float = 0.12
) -> SemanticLossResult:
    """Restore unique substantive paragraphs lost by presentation transforms.

    ``before`` must already have passed legal/fact cleanup. This guard is
    intentionally limited to the four substantive contract sections; it can
    never revive titles, party boilerplate, signatures or execution blanks.
    """
    before_words = section_word_count(before)
    after_words = section_word_count(after)
    if not before_words or after_words >= round(before_words * (1 - loss_threshold)):
        return SemanticLossResult(dict(after), 0, before_words, after_words)

    result = dict(after)
    restored = 0
    neutral = canonical_text(PUBLIC_LABELS["legal_confirmation"])
    for heading in _PROTECTED_CONTRACT_HEADINGS:
        original = before.get(heading, "")
        if not original:
            continue
        for paragraph in _paragraphs(original):
            # Short captions and neutral review warnings are presentation,
            # not substantive obligations worth reviving.
            if (
                len(paragraph.split()) < 14
                or _PLACEHOLDER.search(paragraph)
                or canonical_text(paragraph) == neutral
                or _already_represented(paragraph, "\n".join(result.values()))
            ):
                continue
            current = result.get(heading, "").rstrip()
            result[heading] = f"{current}\n\n{paragraph}".strip()
            restored += 1
    return SemanticLossResult(result, restored, before_words, section_word_count(result))
