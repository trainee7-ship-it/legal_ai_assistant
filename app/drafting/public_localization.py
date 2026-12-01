"""Fill missing public catalogue vocabulary, without sending personal data.

Only schema labels, fixed UI sentences and template names are translated.
No user message, supplied field value, document body, upload or credential is
accepted by this API. The same cache serves chat, preview and all exporters.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from app.drafting.templates.base import CATEGORY_SECTIONS, DraftTemplateDefinition
from app.drafting.workflow_localization import SUPPORTED_WORKFLOW_LANGUAGES
from app.llm.base import ChatMessage

_CACHE: dict[tuple[str, str], str] = {}
_DEFAULTS = json.loads(
    Path(__file__).with_name("workflow_public_strings.json").read_text(encoding="utf-8")
)
_REVISION = hashlib.sha256(
    (
        "template-label-context-v2" + json.dumps(_DEFAULTS, sort_keys=True, ensure_ascii=False)
    ).encode()
).hexdigest()
_IN_FLIGHT: dict[tuple[str, str], asyncio.Task[bool]] = {}
_LOADED: set[str] = set()


def _load_cache(language: str) -> None:
    if language in _LOADED:
        return
    _LOADED.add(language)
    if language == "hindi":
        # Public vocabulary is shipped with the app, so Hindi fallback
        # drafting never needs a cloud translation just to label a field.
        bundled = Path(__file__).parent / "data" / "public_labels_hi.json"
        for key, value in json.loads(bundled.read_text(encoding="utf-8")).items():
            if isinstance(value, str) and _native_text(value, language):
                _CACHE[(language, key)] = value
    from app.core.config import settings

    path = settings.operations_output_dir / "draft_locale_cache" / f"{language}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("labels"), dict):
            return
        same_revision = payload.get("revision") == _REVISION
        for key, value in payload["labels"].items():
            if (
                not isinstance(key, str)
                or not isinstance(value, str)
                or len(value) > 8000
                or not (
                    _native_text(value, language)
                    or (
                        key.startswith("state:")
                        and value.strip().casefold() == key[len("state:") :].strip().casefold()
                    )
                )
            ):
                continue
            # Exact-source entries are safe to reuse after adding new public
            # messages: their key records the precise text translated. Reuse
            # no stale template/context key from a different revision.
            if not same_revision and not key.startswith("source:"):
                continue
            original = _DEFAULTS.get(key)
            if key.startswith("source:"):
                original = key[len("source:") :]
            elif key.startswith("heading:"):
                original = key[len("heading:") :]
            elif key.startswith("profile:"):
                original = key[len("profile:") :].replace("_", " ")
            elif key.startswith("state:"):
                original = key[len("state:") :]
            if original is not None and _placeholders(value) != _placeholders(original):
                continue
            if original is None and (
                not key.startswith(("field:", "title:", "authority:")) or _placeholders(value)
            ):
                continue
            _CACHE[(language, key)] = value
    except (OSError, ValueError):
        return


def _save_cache(language: str) -> None:
    from app.core.config import settings

    directory = settings.operations_output_dir / "draft_locale_cache"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{language}.json"
        temporary = directory / f"{language}.pending"
        temporary.write_text(
            json.dumps(
                {
                    "revision": _REVISION,
                    "labels": {
                        key: value for (lang, key), value in _CACHE.items() if lang == language
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError:
        return  # an unwritable cache never prevents a fully localized draft


def localized_public(key: str, language: str, default: str) -> str:
    return _CACHE.get((language, key), default)


def _placeholders(text: str) -> set[str]:
    return set(re.findall(r"\{[^{}]+\}", text))


def _native_text(text: str, language: str) -> bool:
    ranges = {
        "tamil": (0x0B80, 0x0BFF),
        "telugu": (0x0C00, 0x0C7F),
        "kannada": (0x0C80, 0x0CFF),
        "malayalam": (0x0D00, 0x0D7F),
        "bengali": (0x0980, 0x09FF),
        "assamese": (0x0980, 0x09FF),
        "gujarati": (0x0A80, 0x0AFF),
        "punjabi": (0x0A00, 0x0A7F),
        "odia": (0x0B00, 0x0B7F),
        "urdu": (0x0600, 0x06FF),
        "sindhi": (0x0600, 0x06FF),
        "kashmiri": (0x0600, 0x06FF),
        "santali": (0x1C50, 0x1C7F),
        "manipuri": (0xABC0, 0xABFF),
    }
    if language in {"english", "hinglish"}:
        return True
    lo, hi = ranges.get(language, (0x0900, 0x097F))
    return any(lo <= ord(character) <= hi for character in text)


async def prime_public_labels(
    language: str, template: DraftTemplateDefinition | None, llm: Any
) -> bool:
    if language in {"english", "hinglish"}:
        return True
    if language not in SUPPORTED_WORKFLOW_LANGUAGES:
        return False
    _load_cache(language)
    identity = (language, template.draft_id if template else "")
    if identity in _IN_FLIGHT:
        return await _IN_FLIGHT[identity]
    task = asyncio.create_task(_translate_public_labels(language, template, llm))
    _IN_FLIGHT[identity] = task
    try:
        return await task
    finally:
        _IN_FLIGHT.pop(identity, None)


async def _translate_public_labels(
    language: str, template: DraftTemplateDefinition | None, llm: Any
) -> bool:
    from app.drafting import (
        fallback_phrases,
        field_label_translations,
        heading_translations,
        title_translations,
        wrapper_messages,
    )

    public = {}
    from app.drafting.discovery import INDIAN_STATES

    for state in set(INDIAN_STATES.values()):
        # State names are canonical address data, not interface prose. Models
        # sometimes "translate" Uttarakhand into Hindi Devanagari even when
        # asked for Telugu, creating a plausible-looking wrong-script value.
        # Preserve the official Latin proper name consistently; surrounding
        # field labels and instructions remain localized.
        _CACHE[(language, "state:" + state)] = state
    for key, default in _DEFAULTS.items():
        family, name = key.split(":", 1)
        table = wrapper_messages._MESSAGES if family == "wrapper" else fallback_phrases._PHRASES
        existing = table.get(name, {}).get(language)
        if existing:
            _CACHE[(language, key)] = existing
        elif (language, key) not in _CACHE:
            public[key] = default
    for heading in set(heading_translations._HEADING_TRANSLATIONS).union(
        *map(set, CATEGORY_SECTIONS.values())
    ):
        key = "heading:" + heading
        existing = heading_translations._HEADING_TRANSLATIONS.get(heading, {}).get(language)
        if existing:
            _CACHE[(language, key)] = existing
        elif (language, key) not in _CACHE:
            public[key] = heading
    if template:
        if template.category == "Contract" and language != "hindi":
            from app.drafting.high_risk_content import contract_fallback_clauses

            for clause in contract_fallback_clauses(template.draft_id):
                key = "source:" + clause
                if (language, key) not in _CACHE:
                    public[key] = clause
        if template.draft_id == "divorce_petition":
            from app.drafting.divorce_policy import PUBLIC_TEXT, review_items

            divorce_strings = {
                **{detail: "" for _key, detail in review_items({})},
                "Joint mutual-consent petition": "आपसी सहमति की संयुक्त याचिका",
                "Contested divorce petition": "विवादित तलाक याचिका",
                "Divorce type requires confirmation": "तलाक के प्रकार की पुष्टि आवश्यक है",
                **PUBLIC_TEXT,
            }
            for text, hindi in divorce_strings.items():
                key = "source:" + text
                if language == "hindi" and hindi:
                    _CACHE[(language, key)] = hindi
                elif (language, key) not in _CACHE:
                    public[key] = text
        authority_key = "authority:" + template.draft_id
        if (language, authority_key) not in _CACHE:
            public[authority_key] = template.authority_label
        title_key = "title:" + template.draft_id
        title = title_translations.localized_title(template, language)
        if (language, title_key) not in _CACHE:
            if title != template.name:
                _CACHE[(language, title_key)] = title
            else:
                public[title_key] = template.name
        for field in template.all_fields():
            key = f"field:{template.draft_id}:{field.key}"
            # A shared 'facts' label cannot replace this template's specific
            # 'Facts Showing the Child's Best Interests' question.
            label = (
                field.hindi_label
                if language == "hindi"
                else field_label_translations._FIELD_LABEL_OVERRIDES.get(
                    (template.draft_id, field.key), {}
                ).get(language)
            )
            if (language, key) not in _CACHE:
                if label and label != field.label:
                    _CACHE[(language, key)] = label
                else:
                    public[key] = field.label
        for value in {
            *template.user_roles,
            *template.opposite_party_roles,
            *template.desired_reliefs,
            *template.case_stages,
        }:
            key = "profile:" + value
            if (language, key) not in _CACHE:
                public[key] = value.replace("_", " ")
    if not public:
        return True
    # Exact public labels recur across templates; reuse their translations.
    for key, original in list(public.items()):
        cached = _CACHE.get((language, "source:" + original))
        if cached and _placeholders(cached) == _placeholders(original):
            _CACHE[(language, key)] = cached
            del public[key]
    if not public:
        _save_cache(language)
        return True
    # Bounded batches avoid truncating large first-use language dictionaries.
    # Payloads contain only public schema vocabulary, never personal facts.
    items = list(public.items())
    chunks: list[dict[str, str]] = []
    current: dict[str, str] = {}
    current_characters = 0
    for key, value in items:
        item_characters = len(key) + len(value)
        # Long legal clauses produce much larger translated JSON than short
        # UI labels. Bound both item count and source characters to avoid a
        # syntactically truncated response from lightweight models.
        if current and (len(current) >= 4 or current_characters + item_characters > 1200):
            chunks.append(current)
            current = {}
            current_characters = 0
        current[key] = value
        current_characters += item_characters
    if current:
        chunks.append(current)

    async def translate_chunk(chunk: dict[str, str]) -> dict[str, str]:
        prompt = (
            f"Translate these public legal-drafting interface labels into {language}, in its native script. "
            "Return a JSON object with the EXACT input keys. Preserve all {placeholders} exactly. "
            "Keep recognised command strings in double quotes unchanged. Translate text, not keys. "
            "The standalone label 'To,' is a formal letter's addressee label. "
            "Render it as the natural recipient label used in formal letters in the specified language. "
            "No commentary, invented facts, user names or additions.\n"
            + json.dumps(chunk, ensure_ascii=False)
        )
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = await llm.chat(
                    [ChatMessage(role="user", content=prompt)], temperature=0.0
                )
                result = json.loads(
                    re.sub(r"^```(?:json)?\s*|\s*```$", "", response.content.strip())
                )
                if not isinstance(result, dict) or set(result) != set(chunk):
                    raise ValueError("Incomplete public vocabulary translation")
                return result
            except Exception as exc:  # noqa: BLE001 - bounded provider/format retry
                last_error = exc
                if attempt < 2:
                    # Public catalogue initialization is a cold-start path,
                    # not part of draft-body generation. Serial backoff avoids
                    # the provider burst that previously made every language
                    # after the first one fail immediately.
                    await asyncio.sleep(2.0 * (attempt + 1))
        assert last_error is not None
        raise last_error

    try:
        async with asyncio.timeout(180):
            # Deliberately sequential. Three concurrent batches repeatedly
            # tripped entry-tier RPM limits and left a language half-cached.
            # Each validated chunk is merged and persisted immediately, so a
            # later outage resumes from completed public labels.
            parts: list[dict[str, str]] = []
            for chunk in chunks:
                part = await translate_chunk(chunk)
                parts.append(part)
                for key, value in part.items():
                    if (
                        isinstance(value, str)
                        and value.strip()
                        and len(value) <= 8000
                        and _placeholders(value) == _placeholders(public[key])
                        and (
                            _native_text(value, language)
                            or (
                                key.startswith("state:")
                                and value.strip().casefold() == public[key].strip().casefold()
                            )
                            or (
                                key.startswith("profile:")
                                and value.strip().casefold() == public[key].strip().casefold()
                            )
                        )
                    ):
                        _CACHE[(language, key)] = value
                        _CACHE[(language, "source:" + public[key])] = value
                _save_cache(language)
        translated = {key: value for part in parts for key, value in part.items()}
        if not isinstance(translated, dict) or set(translated) != set(public):
            return False

        def invalid_translation_keys(values: dict[str, Any]) -> list[str]:
            return [
                key
                for key, value in values.items()
                if not isinstance(value, str)
                or not value.strip()
                or len(value) > 8000
                or _placeholders(value) != _placeholders(public[key])
                or not (
                    _native_text(value, language)
                    or (
                        key.startswith("state:")
                        and value.strip().casefold() == public[key].strip().casefold()
                    )
                    # Latin terms of art ("writ of mandamus") are conventionally left
                    # untranslated; only role/relief/stage vocabulary gets this allowance.
                    or (
                        key.startswith("profile:")
                        and value.strip().casefold() == public[key].strip().casefold()
                    )
                )
            ]

        invalid_keys = invalid_translation_keys(translated)
        # A batch can be structurally valid while one proper noun remains in
        # Latin script (observed live with a single state name). Retry only
        # those keys, in a much smaller prompt, instead of discarding dozens
        # of already validated translations or accepting the bad value.
        for _retry in range(2):
            if not invalid_keys:
                break
            replacements = await translate_chunk({key: public[key] for key in invalid_keys})
            translated.update(replacements)
            invalid_keys = invalid_translation_keys(translated)
        for key, value in translated.items():
            if key not in invalid_keys:
                _CACHE[(language, key)] = value
                _CACHE[(language, "source:" + public[key])] = value
        _save_cache(language)
        if invalid_keys:
            import logging

            logging.getLogger(__name__).warning(
                "Invalid public translation for %s: %s values=%r",
                language,
                invalid_keys,
                {key: translated.get(key) for key in invalid_keys},
            )
            return False
        _CACHE.update({(language, key): value for key, value in translated.items()})
        _CACHE.update(
            {(language, "source:" + public[key]): value for key, value in translated.items()}
        )
        _save_cache(language)
        return True
    except Exception as exc:  # noqa: BLE001 - surfaced as an incomplete localization gate
        import logging

        logging.getLogger(__name__).warning(
            "Public localization failed for %s/%s: %s: %s",
            language,
            template.draft_id if template else "shared",
            type(exc).__name__,
            exc,
        )
        return False
