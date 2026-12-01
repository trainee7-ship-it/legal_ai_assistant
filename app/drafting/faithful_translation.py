"""Translate an existing draft without re-drafting it.

Changing a draft's language must not change its content. Re-rendering the
collected fields through the drafting prompt let the model add statutes, new
demands and urgency that the user never asked for, so a language change instead
translates the persisted sections and accepts the result only when the figures,
placeholders, names and size still match the source.
"""

import json
import re

from app.drafting.quality_policy import canonical_text

_PLACEHOLDER = re.compile(r"\[[^\[\]\n]{1,120}\]")
_LEGAL_REFERENCE = re.compile(
    r"\b(?:Act|Code|Section|Sanhita|Adhiniyam)\b|अधिनियम|संहिता|धारा|कलम", re.IGNORECASE
)
_MAX_GROWTH = 1.8
_GROWTH_ALLOWANCE = 300


def translation_prompt(sections: dict[str, str], language: str, problems: list[str]) -> str:
    correction = (
        "\nYour previous reply was rejected: " + "; ".join(problems) + ". Fix exactly that."
        if problems
        else ""
    )
    return (
        f"Translate the values of this JSON object into {language}. It is a legal document "
        "written by the sender.\n"
        "Rules:\n"
        "- Translate only. Do not add, remove, merge, reorder or strengthen any statement.\n"
        "- Do not add any law, Act, section, demand, deadline, urgency, allegation or comment.\n"
        "- Keep every JSON key exactly as it is.\n"
        "- Keep every number and amount in digits, unchanged. Do not add numbering.\n"
        "- Copy personal names, mobile numbers, email addresses and every [bracketed "
        "placeholder] exactly as written.\n"
        "- Reply with one JSON object only."
        f"{correction}\n\n{json.dumps(sections, ensure_ascii=False)}"
    )


def parse_translation(content: str) -> dict[str, str] | None:
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(content[start : end + 1])
    except ValueError:
        return None
    if not isinstance(payload, dict) or not all(isinstance(v, str) for v in payload.values()):
        return None
    return payload


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+", canonical_text(text)))


def translation_problems(
    source: dict[str, str], translated: dict[str, str] | None, fields: dict[str, str]
) -> list[str]:
    """Why `translated` cannot replace `source`; empty when it can."""
    if translated is None:
        return ["the reply was not a JSON object of text values"]
    if set(translated) != set(source):
        return ["the section keys changed"]
    problems: list[str] = []
    if any(source[key].strip() and not translated[key].strip() for key in source):
        problems.append("a section is empty")
    before = "\n".join(source.values())
    after = "\n".join(translated.values())
    missing = _numbers(before) - _numbers(after)
    added = _numbers(after) - _numbers(before)
    if missing:
        problems.append("numbers are missing: " + ", ".join(sorted(missing)))
    if added:
        problems.append("numbers were added: " + ", ".join(sorted(added)))
    lost = [item for item in set(_PLACEHOLDER.findall(before)) if item not in after]
    if lost:
        problems.append("placeholders changed: " + ", ".join(sorted(lost)))
    names = [
        value.strip()
        for key, value in fields.items()
        if key.endswith("_name") and value.strip() and value.strip() in before
    ]
    if any(name not in after for name in names):
        problems.append("a personal name was changed")
    if not _LEGAL_REFERENCE.search(before) and _LEGAL_REFERENCE.search(after):
        problems.append("a legal reference was added")
    if len(after) > len(before) * _MAX_GROWTH + _GROWTH_ALLOWANCE:
        problems.append("text was added")
    return problems
