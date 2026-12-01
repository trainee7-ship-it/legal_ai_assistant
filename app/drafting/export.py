import base64
import html as html_lib
import mimetypes
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import structlog

from app.core.config import settings
from app.core.exceptions import UnsupportedExportError
from app.core.windows_runtime import repair_windows_host_env
from app.observability.metrics import histograms

log = structlog.get_logger(__name__)

# Part 53 "PDF Hindi Rendering + Professional Layout Audit": on Windows,
# WeasyPrint's native GTK3 libraries (Pango/Cairo/GDK-Pixbuf/fontconfig)
# must be registered via `os.add_dll_directory()` BEFORE `import weasyprint`
# -- confirmed directly on this machine: with the GTK3 runtime correctly
# installed and even on `PATH`, `import weasyprint` still failed with
# `OSError: cannot load library 'libgobject-2.0-0'` (error 0x7e, i.e.
# ERROR_MOD_NOT_FOUND for one of libgobject's OWN dependencies) until this
# was added. Root cause: Python 3.8+ changed Windows DLL loading to a safer
# default (`LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`) that no longer searches
# `PATH` to resolve a loaded DLL's transitive dependencies -- only `PATH`
# itself, or directories explicitly registered via `add_dll_directory`, are
# searched for THOSE. Tries `settings.gtk_runtime_bin_path` first (operator
# override), then the two most common install locations (the official
# "GTK3 Runtime for Windows" installer, and MSYS2's ucrt64 environment,
# which is what this was actually verified against). A no-op on non-Windows
# platforms (Linux/Docker installs these as regular shared libraries via the
# system package manager, where the dynamic linker's normal search already
# covers this).
if sys.platform == "win32":
    # Must precede both `add_dll_directory` and the lazy `import weasyprint` in
    # `_html_renderer`: an injected SSLKEYLOGFILE device path makes OpenSSL --
    # pulled in transitively by the GTK stack -- abort the whole process from C
    # rather than raise, which took down the API and every pytest run that
    # rendered a PDF. See `app/core/windows_runtime.py`.
    repair_windows_host_env()

    _GTK_BIN_CANDIDATES = [
        settings.gtk_runtime_bin_path,
        r"C:\Program Files\GTK3-Runtime Win64\bin",
        r"C:\msys64\ucrt64\bin",
        r"C:\msys64\mingw64\bin",
    ]
    for _candidate in _GTK_BIN_CANDIDATES:
        if _candidate and Path(_candidate).is_dir():
            try:
                os.add_dll_directory(_candidate)
            except OSError:  # pragma: no cover - defensive, e.g. already added
                pass

from app.core.optional_deps import load_attr
from app.drafting.advocate_register import (
    FLOWING_BODY_ORDER,
    FLOWING_KEEP_HEADING,
    FLOWING_LEAD_HEADINGS,
)
from app.drafting.fallback_phrases import phrase
from app.drafting.heading_translations import translated_heading


# Phase 1 item 8: python-docx was imported at module scope here, and this
# module is reachable from `ChatService` (chat_service -> drafting.conversation
# -> drafting.engine -> drafting.export). A host without python-docx therefore
# could not start plain legal chat, a feature that never produces a .docx.
# Bound at export time instead, so a missing library degrades to
# "DOCX export is unavailable, here is what to install" on the one endpoint
# that needs it. `load_attr` caches, so the repeated lookups below are free
# after the first call.
def _docx() -> tuple[Any, Any, Any, Any]:
    """python-docx's `Document`, `qn` and the two unit helpers, as one tuple."""
    return (
        load_attr("docx", "Document", feature="DOCX export"),
        load_attr("docx.oxml.ns", "qn", feature="DOCX export"),
        load_attr("docx.shared", "Inches", feature="DOCX export"),
        load_attr("docx.shared", "Pt", feature="DOCX export"),
    )


def _html_renderer() -> Any:
    """Load the optional PDF renderer only when a PDF is requested."""
    try:
        from weasyprint import HTML
    except (ImportError, OSError) as exc:
        raise UnsupportedExportError(
            "PDF export is unavailable because the server's WeasyPrint/GTK runtime is not installed. "
            "DOCX, TXT, and RTF exports remain available.",
            {"format": "pdf", "reason": str(exc)},
        ) from exc
    # D2: partially mitigates WeasyPrint's own Indic-vowel-sign /ToUnicode
    # CMap corruption (see app/drafting/_weasyprint_indic_cmap_patch.py and
    # app/drafting/pdf_text_integrity.py for what this does and does not
    # fix) -- applied here, right after WeasyPrint itself is confirmed
    # importable, so every PDF export goes through the corrected code path.
    # Idempotent and fails safe (never raises) if the installed WeasyPrint
    # version has moved.
    from app.drafting._weasyprint_indic_cmap_patch import apply_patch

    apply_patch()
    return HTML


# Part 53 "PDF Hindi Rendering + Professional Layout Audit": PDF generation
# moved from reportlab to WeasyPrint.
#
# ROOT CAUSE of the Hindi/Tamil/Telugu/Kannada/Bengali corruption this
# replaces: reportlab has no OpenType complex-script shaping engine. It maps
# each Unicode codepoint straight through the font's `cmap` table to a single
# glyph and lays glyphs out in logical (storage) order -- it never runs GSUB
# (ligature substitution, e.g. Devanagari क्ष/त्र/ज्ञ) or GPOS/reordering
# (e.g. a pre-base matra like ि, which is stored AFTER its consonant in
# Unicode but must render BEFORE it). Nirmala UI -- the font already in use
# -- is a proper pan-Indic font with full shaping tables; reportlab simply
# never invoked them, for ANY of the five scripts this app supports
# (Devanagari, Tamil, Telugu, Kannada, Bengali are all complex/abugida
# scripts with the same class of requirement). Since a PDF's content stream
# bakes in exact glyph IDs at generation time (a viewer cannot re-shape
# already-written glyphs), this could only be fixed at generation time.
#
# WeasyPrint renders HTML/CSS through Pango+HarfBuzz+FreeType, the same
# shaping stack browsers use, so it shapes all five scripts correctly for
# free. It requires the GTK3 runtime's native libraries (Pango/Cairo/
# GDK-Pixbuf/fontconfig) to be present on the host -- confirmed working after
# installing the GTK3 Runtime for Windows (`libgobject-2.0-0` etc. resolve).
# On Linux, `apt-get install libpango-1.0-0 libpangocairo-1.0-0` (or the
# equivalent) provides the same libraries.
#
# DOCX and TXT export are UNCHANGED (both were already correct: Word/
# LibreOffice shape text themselves when DISPLAYING a .docx, and plain text
# carries no glyph rendering at all -- the corruption was specific to the
# one format, PDF, where WE controlled exact glyph placement at generation
# time).
#
# D2 (separate, still-open defect): correct on-screen rendering above does
# NOT mean correct TEXT EXTRACTION back out of the generated PDF -- a
# WeasyPrint bug in its own glyph-to-`/ToUnicode` CMap mapping corrupts
# copy-paste/`pypdf`/`pymupdf` extraction of these same pre-base-reordered
# Indic vowel signs, confirmed live 2026-09-23. See
# `app.drafting.pdf_text_integrity`'s module docstring for the full root
# cause, `tests/test_pdf_text_extraction_integrity.py` for the pinned
# regression, and `scripts/verify_pdf_text_extraction.py` to check any PDF.

# Windows 10/11 ships Nirmala UI (a TrueType Collection covering Devanagari
# and the other four scripts this app localizes into) as an installed system
# font -- referenced here by family name via CSS `local()`, which WeasyPrint/
# Pango resolves through the OS's own font database, rather than pointing at
# the raw .ttc file (a TrueType Collection has no single well-supported way
# to select "face index 0" through a plain CSS `url()`). `pdf_unicode_font_path`
# lets a Linux/Docker deployment without Nirmala UI installed point at an
# actual TTF instead (e.g. Noto Sans Devanagari via `fonts-noto-core`) --
# tried first via `url()`, since an explicit operator-configured override is
# more trustworthy than guessing at what's on the system.
_FONT_FAMILY = "DraftUnicodeFont"
_BUNDLED_FONT_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"
_BUNDLED_SCRIPT_FONTS: dict[str, Path] = {
    "ol_chiki": _BUNDLED_FONT_DIR / "NotoSansOlChiki-wght.ttf",
    "meetei_mayek": _BUNDLED_FONT_DIR / "NotoSansMeeteiMayek-wght.ttf",
}

# Part 57 "Drafting Lifecycle Redesign": script-family routing, replacing the
# single hardcoded "Nirmala UI" applied to every language regardless of
# script. Each language maps to a script family; each family maps to the
# system font name(s) to try via CSS `local()`. Devanagari/Bengali/Gurmukhi/
# Gujarati/Odia/Tamil/Telugu/Kannada/Malayalam all resolve to the SAME
# physical font (Nirmala UI is one pan-Indic TTC covering all nine) -- this
# table doesn't change their rendering at all, it exists so the two genuinely
# different cases can be expressed cleanly:
#   - perso_arabic (Urdu/Sindhi/Kashmiri): Tahoma, the only Arabic-script-
#     capable font installed on this server (confirmed via `Get-ChildItem
#     C:\\Windows\\Fonts`) -- Naskh style, not the Nastaliq calligraphic style
#     conventional for Urdu, but WeasyPrint/Pango still shape it correctly
#     (proper joining forms, RTL). Swappable via `pdf_script_font_paths`.
#   - ol_chiki (Santali) / meetei_mayek (Manipuri): bundled OFL-licensed Noto
#     fonts are resolved by `_script_font_override`; the empty tuples prevent
#     an unreliable host-font fallback when those packaged files are absent.
_SCRIPT_FONTS: dict[str, tuple[str, ...]] = {
    "devanagari": ("Nirmala UI", "Nirmala Text"),
    "bengali": ("Nirmala UI", "Nirmala Text"),
    "gurmukhi": ("Nirmala UI", "Nirmala Text"),
    "gujarati": ("Nirmala UI", "Nirmala Text"),
    "odia": ("Nirmala UI", "Nirmala Text"),
    "tamil": ("Nirmala UI", "Nirmala Text"),
    "telugu": ("Nirmala UI", "Nirmala Text"),
    "kannada": ("Nirmala UI", "Nirmala Text"),
    "malayalam": ("Nirmala UI", "Nirmala Text"),
    "perso_arabic": ("Tahoma",),
    "ol_chiki": (),
    "meetei_mayek": (),
    "latin": (
        "Times New Roman",
        "Liberation Serif",
        "Tinos",
        "Noto Serif",
        "Nirmala UI",
        "Nirmala Text",
    ),
}

# DOCX-only: the font NAME embedded for a script with no server-side font at
# all -- Word/LibreOffice substitutes fonts at OPEN time on the end user's
# own machine, a much weaker requirement than server-side PDF glyph
# rasterization, so a DOCX can still correctly name "Noto Sans Ol Chiki" even
# though this server can't render it into a PDF.
_MISSING_FONT_DOCX_NAMES: dict[str, str] = {
    "ol_chiki": "Noto Sans Ol Chiki",
    "meetei_mayek": "Noto Sans Meetei Mayek",
}

_LANGUAGE_SCRIPT: dict[str, str] = {
    "hindi": "devanagari",
    "marathi": "devanagari",
    "sanskrit": "devanagari",
    "konkani": "devanagari",
    "nepali": "devanagari",
    "maithili": "devanagari",
    "dogri": "devanagari",
    "bodo": "devanagari",
    "bengali": "bengali",
    "assamese": "bengali",
    "punjabi": "gurmukhi",
    "gujarati": "gujarati",
    "odia": "odia",
    "tamil": "tamil",
    "telugu": "telugu",
    "kannada": "kannada",
    "malayalam": "malayalam",
    "urdu": "perso_arabic",
    "sindhi": "perso_arabic",
    "kashmiri": "perso_arabic",
    "santali": "ol_chiki",
    "manipuri": "meetei_mayek",
    "english": "latin",
    "hinglish": "latin",
}

# Scripts requiring right-to-left layout -- Urdu/Sindhi/Kashmiri (Perso-
# Arabic) only; every other supported script is left-to-right.
_RTL_SCRIPTS = {"perso_arabic"}


_LIST_ITEM_LINE = re.compile(r"^\s*(?:\d+[.)]|\((?:[a-zA-Z]{1,4}|\d{1,2})\)|[^\W\d_][)])\s+")


def _paragraph_blocks(text: str) -> list[str]:
    """Paragraphs of `text`, with each item of a numbered/lettered list on its own.

    A list typed as "1. a\\n2. b" would otherwise be one paragraph, and the
    hanging indent (which only applies to a paragraph's first line) would
    misalign every item after the first.
    """
    blocks: list[str] = []
    for paragraph in text.split("\n\n") or [""]:
        lines = paragraph.splitlines()
        marked = [bool(_LIST_ITEM_LINE.match(line)) for line in lines]
        if len(lines) > 1 and all(marked[1:]):
            blocks.extend(line for line in lines if line.strip())
        else:
            blocks.append(paragraph)
    return blocks


_AMOUNT_AFTER_MARKER = re.compile(
    r"(?P<marker>(?:Rs\.?|INR|₹|रु\.?|रू\.?)\s*)(?P<number>\d{4,})(?![\d,])(?P<tail>(?:/-)?)"
)
_AMOUNT_AFTER_LABEL = re.compile(r"(?P<label>\((?:Rs\.?|INR)\)\s*:\s*)(?P<number>\d{4,})(?![\d,])")
_AMOUNT_BEFORE_WORD = re.compile(
    r"(?<![\d,.])(?P<number>\d{4,})(?![\d,])(?=\s*(?:रुपये|रुपए|rupees|Rupees))"
)
_AMOUNT_WORDS_FOLLOW = re.compile(r"\s*\((?:Rupees|रुपये|रुपए)", re.IGNORECASE)


def normalize_salutation(text: str) -> str:
    """ "महोदय / महोदया" -> "महोदय": a typed letter addresses one person in one form."""
    return re.sub(r"महोदया?\s*/\s*महोदया?", "महोदय", text)


def _indian_grouping(digits: str) -> str:
    """ "250000" -> "2,50,000" (lakh/crore grouping)."""
    head, last3 = digits[:-3], digits[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join([*groups, last3])


def format_indian_amounts(text: str) -> str:
    """Group rupee figures the Indian way: "Rs. 15000" -> "Rs. 15,000/-".

    Only a figure sitting right after a rupee marker (or right before "रुपये"/
    "rupees") is touched, so cheque numbers, dates and other identifiers never
    change. "/-" is added when the figure is followed by its amount in words.
    """

    def with_marker(match: re.Match[str]) -> str:
        grouped = _indian_grouping(match["number"])
        tail = match["tail"]
        if not tail and _AMOUNT_WORDS_FOLLOW.match(text, match.end()):
            tail = "/-"
        return f"{match['marker'].rstrip()}\u00a0{grouped}{tail}"

    text = _AMOUNT_AFTER_LABEL.sub(
        lambda match: f"{match['label']}{_indian_grouping(match['number'])}", text
    )
    text = _AMOUNT_AFTER_MARKER.sub(with_marker, text)
    return _AMOUNT_BEFORE_WORD.sub(lambda match: _indian_grouping(match["number"]), text)


_WITNESS_LABELS: dict[str, tuple[str, str, str, str]] = {
    "english": ("WITNESSES:", "Signature", "Name", "Address"),
    "hinglish": ("WITNESSES:", "Signature", "Name", "Address"),
    "hindi": ("साक्षी:", "हस्ताक्षर", "नाम", "पता"),
}


def _witness_labels(language: str, sections: dict[str, str]) -> tuple[str, str, str, str] | None:
    """Two blank witness lines under a contract's signatures (languages with reviewed labels only)."""
    return _WITNESS_LABELS.get(language) if "Signatures" in sections else None


def _localized_sections(sections: dict[str, str], language: str) -> dict[str, str]:
    """Month names in the document's own language (stored draft text is untouched)."""
    from app.drafting.localized_dates import localize_english_dates

    return {
        key: normalize_salutation(format_indian_amounts(localize_english_dates(value, language)))
        for key, value in sections.items()
    }


def _script_for(language: str) -> str:
    # Unrecognized language strings default to "devanagari" -- matches the
    # OLD unconditional behavior (every language always used Nirmala UI)
    # exactly, for any language not in the table above.
    return _LANGUAGE_SCRIPT.get(language, "devanagari")


def _is_rtl(language: str) -> bool:
    return _script_for(language) in _RTL_SCRIPTS


def _script_font_override(script: str) -> str:
    configured = settings.pdf_script_font_paths.get(script) or settings.pdf_unicode_font_path
    if configured and Path(configured).is_file():
        return configured
    bundled = _BUNDLED_SCRIPT_FONTS.get(script)
    return str(bundled) if bundled and bundled.is_file() else ""


def _font_face_css(language: str) -> str:
    script = _script_for(language)
    sources = []
    override = _script_font_override(script)
    if override and Path(override).exists():
        sources.append(f"url('{Path(override).resolve().as_uri()}')")
    for family in _SCRIPT_FONTS.get(script, ()):
        sources.append(f"local('{family}')")
    if not sources:
        # Reached only by the page-count probe for a script with neither an
        # override nor a system font (`PdfDraftExporter.export()` itself
        # raises before ever reaching here) -- degrades to the Pango/browser
        # default rather than an invalid empty `src:`.
        return f"@font-face {{ font-family: '{_FONT_FAMILY}'; }}"
    regular = f"@font-face {{ font-family: '{_FONT_FAMILY}'; font-weight: 400; src: {', '.join(sources)}; }}"
    bold_sources = []
    if script == "latin":
        windows_bold = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "timesbd.ttf"
        if windows_bold.is_file() and not override:
            bold_sources.append(f"url('{windows_bold.resolve().as_uri()}')")
    for family in _SCRIPT_FONTS.get(script, ()):
        bold_sources.append(f"local('{family} Bold')")
    if not bold_sources:
        return regular
    return (
        regular
        + f"\n@font-face {{ font-family: '{_FONT_FAMILY}'; font-weight: 700; src: {', '.join(bold_sources)}; }}"
    )


def _docx_font_name(language: str) -> str:
    script = _script_for(language)
    families = _SCRIPT_FONTS.get(script, ())
    if families:
        return families[0]
    return _MISSING_FONT_DOCX_NAMES.get(script, "Nirmala UI")


def _set_rtl(paragraph: Any) -> None:
    """Marks a python-docx paragraph right-to-left (`w:bidi`) -- python-docx
    has no first-class API for this, so it's set directly on the paragraph's
    XML properties, the same way Word itself represents "Right-to-left
    paragraph direction" in the underlying OOXML.
    """
    qn = load_attr("docx.oxml.ns", "qn", feature="DOCX export")
    paragraph_properties = paragraph._p.get_or_add_pPr()
    paragraph_properties.append(paragraph_properties.makeelement(qn("w:bidi"), {}))


# Fixed filing typography. The earlier exporter manufactured length with a
# decorative cover and a forced signature-only page. That looked unlike an
# authority-facing Indian application and produced conspicuously empty pages.
# Pagination now follows substantive content; the drafting engine, not blank
# stationery, is responsible for the three-page content target.
_LAYOUT: dict[str, float] = {
    # Matches the Delhi High Court's Practice Direction on document
    # formatting (Registrar General, in force w.e.f. 01.11.2022): "A4 size
    # paper... for all kinds of pleadings contained in petitions,
    # affidavits, applications or other documents etc... font -- Times New
    # Roman, font size 14, in 1.5 line spacing... with margin of 4 cm on
    # left & right and 2 cm on top & bottom." Applied uniformly (title,
    # heading, and body all 14pt) -- the Direction names one font size for
    # the document's own text and a SEPARATE, smaller size only for
    # quotations/indents (font 12, single spacing), which this app has no
    # distinct "quotation block" concept for yet; a real title/heading/body
    # size cascade is not part of the Direction and isn't invented here.
    # Times New Roman was already `_SCRIPT_FONTS["latin"]`'s first choice
    # for English/Hinglish (see below) -- no change needed there.
    "margin_v": 2 / 2.54,
    "margin_h": 4 / 2.54,
    "title": 14,
    "heading": 14,
    "body": 14,
    "leading_ratio": 1.5,
    "para_gap": 7,
    "heading_gap": 10,
}

# Headings right-aligned as the signature block, across every skeleton: the
# unified Notice/Complaint skeleton renamed "Signature" to "Signature Block"
# (Part 56), but Affidavit/Application (RTI) still use the original
# "Signature" heading.
_SIGNATURE_HEADINGS = {"Signature", "Signature Block"}


def _recipient_label(language: str) -> str:
    return (
        "To" if language in {"english", "hinglish"} else translated_heading("Recipient", language)
    )


_REVIEW_NOTICE = {
    "english": "AI-assisted legal draft. Review and approval by a qualified advocate is required before filing, signing, service, or submission.",
    "hindi": "यह एआई-सहायित कानूनी मसौदा है। दाखिल, हस्ताक्षरित, तामील या प्रस्तुत करने से पहले योग्य अधिवक्ता द्वारा समीक्षा और अनुमोदन आवश्यक है।",
    "hinglish": "Yeh AI-assisted legal draft hai. Filing, signing, service ya submission se pehle qualified advocate se review aur approval zaroor karayein.",
    "marathi": "हा एआय-सहाय्यित कायदेशीर मसुदा आहे. दाखल, स्वाक्षरी किंवा सादर करण्यापूर्वी पात्र वकिलाकडून तपासणी आवश्यक आहे.",
    "gujarati": "આ એઆઈ-સહાયિત કાનૂની મુસદ્દો છે. દાખલ, સહી અથવા રજૂ કરતાં પહેલાં લાયક વકીલ દ્વારા સમીક્ષા જરૂરી છે.",
    "bengali": "এটি এআই-সহায়িত আইনি খসড়া। দাখিল, স্বাক্ষর বা জমা দেওয়ার আগে যোগ্য আইনজীবীর পর্যালোচনা প্রয়োজন।",
    "punjabi": "ਇਹ ਏਆਈ-ਸਹਾਇਤ ਕਾਨੂੰਨੀ ਮਸੌਦਾ ਹੈ। ਦਾਖ਼ਲ, ਦਸਤਖ਼ਤ ਜਾਂ ਜਮ੍ਹਾਂ ਕਰਨ ਤੋਂ ਪਹਿਲਾਂ ਯੋਗ ਵਕੀਲ ਤੋਂ ਸਮੀਖਿਆ ਲਾਜ਼ਮੀ ਹੈ।",
    "tamil": "இது ஏஐ உதவியுடன் தயாரிக்கப்பட்ட சட்ட வரைவு. தாக்கல், கையொப்பம் அல்லது சமர்ப்பிப்புக்கு முன் தகுதியான வழக்கறிஞரின் பரிசீலனை அவசியம்.",
    "telugu": "ఇది ఏఐ సహాయంతో రూపొందించిన న్యాయ ముసాయిదా. దాఖలు, సంతకం లేదా సమర్పణకు ముందు అర్హతగల న్యాయవాది సమీక్ష అవసరం.",
    "kannada": "ಇದು ಎಐ ಸಹಾಯದಿಂದ ಸಿದ್ಧಪಡಿಸಿದ ಕಾನೂನು ಕರಡು. ಸಲ್ಲಿಕೆ, ಸಹಿ ಅಥವಾ ದಾಖಲಿಸುವ ಮೊದಲು ಅರ್ಹ ವಕೀಲರ ಪರಿಶೀಲನೆ ಅಗತ್ಯ.",
    "malayalam": "ഇത് എഐ സഹായത്തോടെ തയ്യാറാക്കിയ നിയമ കരടാണ്. ഫയൽ ചെയ്യുന്നതിനോ ഒപ്പിടുന്നതിനോ സമർപ്പിക്കുന്നതിനോ മുമ്പ് യോഗ്യനായ അഭിഭാഷകന്റെ പരിശോധന ആവശ്യമാണ്.",
    "urdu": "یہ اے آئی کی مدد سے تیار کردہ قانونی مسودہ ہے۔ داخل کرنے، دستخط یا جمع کرانے سے پہلے مستند وکیل سے جائزہ ضروری ہے۔",
}


def _review_notice(language: str) -> str:
    return _REVIEW_NOTICE.get(language, _REVIEW_NOTICE["english"])


# Labels for the printed notarization attestation block, in the languages this
# app fully localizes. Falls back to English elsewhere -- an English label over
# correct data is safe; a mistranslated legal label is not.
_NOTARIZATION_LABELS: dict[str, dict[str, str]] = {
    "english": {
        "title": "NOTARIZATION RECORD",
        "notary": "Notary",
        "registration": "Registration No.",
        "jurisdiction": "Jurisdiction",
        "date": "Notarized on",
        "hash": "Document SHA-256",
        "verify": "Verify at",
    },
    "hindi": {
        "title": "नोटरीकरण अभिलेख",
        "notary": "नोटरी",
        "registration": "पंजीकरण संख्या",
        "jurisdiction": "क्षेत्राधिकार",
        "date": "नोटरीकरण दिनांक",
        "hash": "दस्तावेज़ SHA-256",
        "verify": "सत्यापन हेतु",
    },
}


def _notarization_labels(language: str) -> dict[str, str]:
    return _NOTARIZATION_LABELS.get(language, _NOTARIZATION_LABELS["english"])


def _notarization_rows(
    attestation: "NotarizationAttestation", language: str
) -> tuple[str, list[tuple[str, str]]]:
    """`(title, [(label, value), ...])` for the printed attestation block.

    Shared by every exporter. Until Phase 1 only `PdfDraftExporter` rendered an
    attestation at all, so a notarized document downloaded as DOCX, TXT or RTF
    came out with no notary, no registration number, no document hash and no
    verification URL -- indistinguishable from an ordinary unnotarized draft,
    and with nothing on it for a recipient to check. The rows are built once,
    here, so that cannot silently happen again for one format.
    """
    labels = _notarization_labels(language)
    return labels["title"], [
        (labels["notary"], attestation.notary_name),
        (labels["registration"], attestation.notary_registration_number),
        (labels["jurisdiction"], attestation.jurisdiction_state),
        (labels["date"], attestation.notarized_on),
        (labels["hash"], attestation.document_hash),
        (labels["verify"], attestation.verification_url),
    ]


def _notarization_block_text(attestation: "NotarizationAttestation", language: str) -> list[str]:
    """The attestation as plain lines, for the non-HTML exporters.

    Carries no QR: the QR is an inline SVG (see `app/notarization/qr.py`) and
    only the PDF pipeline renders vector artwork. It encodes nothing but the
    verification URL, which IS present here -- so a TXT/RTF recipient can still
    verify the record, just by typing the link rather than scanning it.
    """
    title, rows = _notarization_rows(attestation, language)
    lines = ["", title, "-" * len(title)]
    lines.extend(f"{label}: {value}" for label, value in rows)
    return lines


def _notarization_block_html(attestation: "NotarizationAttestation", language: str) -> str:
    """The printed attestation block for a NOTARIZED document.

    Reached only when `ExportOptions.notarization` is set, which the
    notarization service does only for a document a verified notary approved.
    The wording states that this is the PLATFORM's record of the
    notarization -- it never claims to be, or to substitute for, the notary's
    own seal and signature.
    """
    labels = _notarization_labels(language)
    title, rows = _notarization_rows(attestation, language)
    # The hash and the verification URL are long unbroken strings; they keep
    # the `hash` class so the stylesheet can wrap them mid-token.
    unbroken = {labels["hash"], labels["verify"]}
    parts = ["<section class='notarization-block'>", f"<h2>{_escape(title)}</h2>"]
    parts.extend(
        f"<p class='row{' hash' if label in unbroken else ''}'>"
        f"<strong>{_escape(label)}:</strong> {_escape(value)}</p>"
        for label, value in rows
    )
    if attestation.verification_qr_svg:
        # Inline SVG, already built by `app/notarization/qr.py`, which refuses
        # to produce one for any non-notarized status.
        parts.append(f"<div class='notarization-qr'>{attestation.verification_qr_svg}</div>")
    parts.append("</section>")
    return "\n".join(parts)


@dataclass(frozen=True)
class ExportOptions:
    # Off by default by product decision: a "DRAFT" wash across every page made
    # the finished document look provisional to whoever it is handed to (a
    # police station, a landlord, a bank), which is not what the user wants
    # from a document they are about to sign and submit. The AI-generated-draft
    # disclaimer that accompanies every export already carries the
    # "get this reviewed by an advocate" message, in words, without defacing
    # the page. Callers that DO want one still pass `watermark=True`.
    watermark: bool = False
    sign: bool = False
    watermark_text: str = settings.draft_watermark_text
    watermark_image_path: str = settings.draft_watermark_image_path
    signature_image_path: str = settings.draft_signature_image_path
    signing_certificate_path: str = settings.draft_signing_certificate_path
    signing_key_path: str = settings.draft_signing_key_path
    signing_key_passphrase: str = settings.draft_signing_key_passphrase
    signing_reason: str = settings.draft_signing_reason
    include_header_footer: bool = True
    document_version: int = 1
    generated_on: str = ""
    # Set ONLY for a document whose status is `notarized` (see
    # `app/notarization/`). Its presence is what adds the attestation block
    # and the verification QR to the export. Everything in it comes from the
    # notarization record written by a verified notary's approval -- nothing
    # here is generated, and there is no code path that populates it from a
    # draft, a signature, or an upload.
    notarization: "NotarizationAttestation | None" = None
    # Advocate-register redesign: renders as one continuous flowing letter
    # (no "Facts of the Case"/"Legal Position"/"Prayer" headings -- see
    # `advocate_register.FLOWING_LETTER_DRAFTS`'s own docstring for the real
    # complaint this was confirmed against) instead of the normal headed
    # layout. Set by the caller, which already knows the template's
    # `draft_id` -- this module works from `sections`/`template_name` alone
    # and has no `draft_id` of its own to check.
    flowing_letter: bool = False
    layout_profile: str = "court"
    review_pending: bool = False
    review_label: str = ""
    # Review state belongs in the application, not on the document face.
    show_review_status: bool = False
    # Pagination follows content. Kept only for callers that still pass it;
    # nothing forces a page break to reach a page count any more.
    minimum_pages: int = 1
    template_id: str = ""
    overview_rows: tuple[tuple[str, str], ...] = ()
    include_overview: bool = False
    stamp_paper_mode: bool = False
    stamp_paper_guide: bool = False
    compact_letter: bool = False
    acknowledgement_box: bool = False
    particulars: tuple[tuple[str, str], ...] = ()
    enclosures: tuple[str, ...] = ()


def layout_for(options: ExportOptions, language: str = "english") -> dict[str, float]:
    """Typography for one document.

    Font size, title/heading size and page margins ALWAYS come from `_LAYOUT`
    (the High Court filing standard) for every layout profile and language.
    Nothing here may enlarge text or widen margins to make a document fill
    more pages -- only line leading and paragraph gaps vary, and only for the
    shaped-script / Perso-Arabic cases whose glyphs genuinely need it.
    """
    if options.layout_profile not in {"court", "letter", "agreement", "instrument"}:
        raise ValueError("Unknown draft layout profile")
    if options.layout_profile == "letter" and options.compact_letter:
        return {
            "margin_v": 1.0,
            "margin_h": 1.0,
            "title": 13,
            "heading": 12,
            "body": 12,
            "leading_ratio": 1.25,
            "para_gap": 5,
            "heading_gap": 8,
        }
    script = _script_for(language)
    native_script = script != "latin"
    leading = 1.6 if script == "perso_arabic" else _LAYOUT["leading_ratio"]
    return {
        **_LAYOUT,
        "leading_ratio": leading,
        "para_gap": 8 if native_script or options.layout_profile == "court" else 7,
        "heading_gap": 11,
    }


def profile_for_template(template: Any) -> str:
    """Select by purpose/forum, not by the language or an uploaded example."""
    if template.category == "Contract":
        return "agreement"
    if template.category == "Testamentary":
        return "instrument"
    if template.category in {"Pleading", "Affidavit"} or any(
        re.search(r"court|tribunal|commission", forum, re.IGNORECASE) for forum in template.forums
    ):
        return "court"
    return "letter"


def flowing_for_template(template: Any) -> bool:
    """THE rule for "render as a letter, not a headed form" -- shared by the API export,
    the QA matrix and every script, so a preview can never disagree with a download."""
    from app.drafting import advocate_register

    return bool(
        template.category == "Notice"
        or (template.category == "Application" and profile_for_template(template) == "letter")
        or template.draft_id in advocate_register.FLOWING_LETTER_DRAFTS
    )


def export_options_for_template(
    template: Any, base: "ExportOptions | None" = None, **overrides: Any
) -> "ExportOptions":
    """`ExportOptions` with the template-derived layout fields filled in (single source)."""
    from dataclasses import replace

    return replace(
        base or ExportOptions(),
        template_id=template.draft_id,
        layout_profile=profile_for_template(template),
        flowing_letter=flowing_for_template(template),
        **overrides,
    )


def split_sender_block(sections: dict[str, str]) -> tuple[str, dict[str, str]]:
    """The "who this letter is from" block, and the sections without it.

    An explicit "Sender Details" always qualifies. An "Applicant Details" block does
    only when it is a bare contact block (a name plus a mobile/phone/email line) --
    not a sworn opening sentence such as "I, X, residing at ..., state as under"
    (which is body text) and not an arbitrary short paragraph.
    """
    contact_marker = re.compile(r"मोबाइल|फोन|ईमेल|mobile|phone|email|e-mail|@|\d{10}", re.IGNORECASE)
    for key in ("Sender Details", "Applicant Details"):
        text = sections.get(key, "").strip()
        if not text:
            continue
        bare = (
            len(text.splitlines()) <= 4
            and len(text) < 200
            and not re.search(r"[.।?!]|\bI\b|मैं", text)
            and contact_marker.search(text)
        )
        if key == "Sender Details" or bare:
            return text, {k: v for k, v in sections.items() if k != key}
    return "", sections


def letter_body_items(sections: dict[str, str], language: str) -> list[tuple[str, str]]:
    """Common reading order for letters, including administrative applications."""
    body_order = (
        "Salutation",
        "Introduction",
        "Applicant Details",
        "Complainant Details",
        "Sender Details",
        "Facts of the Case",
        "Legal Position",
        "Consequences",
        "Prayer",
        "Request",
        "Verification",
    )
    excluded = {
        "Recipient",
        "To",
        "Subject",
        "Title",
        "Disclaimer",
        *FLOWING_KEEP_HEADING,
        *_SIGNATURE_HEADINGS,
    }
    order = [key for key in body_order if key in sections]
    order += [key for key in sections if key not in excluded and key not in order]
    items = [(key, sections[key]) for key in order if sections[key].strip()]
    formatted = []
    for key, text in items:
        if key == "Facts of the Case":
            paragraphs = [
                paragraph.strip()
                for paragraph in re.split(r"\n\n+|\n(?=\d+[.)]\s)", text)
                if paragraph.strip()
            ]
            numbered = []
            index = 0
            for paragraph in paragraphs:
                existing = re.match(r"^(\d+)[.)][\s\u200b]+", paragraph)
                first_line = paragraph.splitlines()[0].rstrip()
                if existing:
                    index = int(existing[1])
                    numbered.append(paragraph)
                elif paragraph.rstrip().endswith((":", "：")) or first_line.endswith((":", "：")):
                    numbered.append(paragraph)
                else:
                    index += 1
                    numbered.append(f"{index}. {paragraph}")
            text = "\n\n".join(numbered)
        formatted.append((key, text))
    items = formatted
    if "Applicant Details" in sections and "Introduction" not in sections and "Request" in sections:
        request = sections["Request"]
        first, separator, rest = request.partition("\n\n")
        if (
            separator
            and len(first) < 70
            and first.rstrip().endswith((",", ":"))
            and not re.search(r"\d", first)
        ):
            items = [(key, rest if key == "Request" else text) for key, text in items]
            items.insert(0, ("Salutation", first))
    return items


# Addressee openers a model may already have written on its own line.
_ADDRESSEE_OPENERS = ("To", "प्रति", "सेवा में")


def recipient_block(recipient: str, language: str) -> str:
    label = _recipient_label(language)
    openers = "|".join(re.escape(word) for word in (label, *_ADDRESSEE_OPENERS))
    if re.match(r"^(?:" + openers + r")\s*[,，:：]?\s*(?:\n|$)", recipient.strip(), re.IGNORECASE):
        return recipient
    return f"{label},\n{recipient}"


@dataclass(frozen=True)
class NotarizationAttestation:
    """Facts copied from an approved notarization record, for printing.

    Deliberately holds no notary SEAL or signature image: this platform never
    generates either. The block it produces states that the notarization is
    recorded on this platform and directs the reader to verify it, which is
    the only claim we are entitled to make.
    """

    notary_name: str
    notary_registration_number: str
    jurisdiction_state: str
    notarized_on: str
    document_hash: str
    verification_url: str
    verification_qr_svg: str


def _file_data_uri(path_value: str) -> str:
    path = Path(path_value)
    if not path.is_file():
        raise ValueError(f"Configured export image does not exist: {path}")
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime_type};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _sign_pdf(input_path: Path, output_path: Path, options: ExportOptions) -> None:
    if not options.signing_certificate_path or not options.signing_key_path:
        raise ValueError(
            "PDF signing requires DRAFT_SIGNING_CERTIFICATE_PATH and DRAFT_SIGNING_KEY_PATH."
        )
    try:
        from pyhanko.pdf_utils.incremental_writer import IncrementalPdfFileWriter
        from pyhanko.sign import signers
    except ImportError as exc:  # pragma: no cover - dependency installation issue
        raise RuntimeError("Install pyHanko to enable cryptographic PDF signing.") from exc

    # pyHanko ships a `py.typed` marker but `SimpleSigner.load` itself carries
    # no annotations, so strict mypy rejects the call as untyped. This is a
    # third-party stub gap, not a defect here: the argument types are checked
    # by pyHanko at runtime and the call is exercised by the PDF-signing tests.
    # Scoped to this one call rather than relaxing `disallow_untyped_calls`.
    signer = signers.SimpleSigner.load(  # type: ignore[no-untyped-call]
        cert_file=options.signing_certificate_path,
        key_file=options.signing_key_path,
        key_passphrase=options.signing_key_passphrase.encode() or None,
    )
    metadata = signers.PdfSignatureMetadata(
        field_name="LegalDraftSignature", reason=options.signing_reason
    )
    with input_path.open("rb") as source, output_path.open("wb") as destination:
        writer = IncrementalPdfFileWriter(source)
        signers.PdfSigner(metadata, signer=signer).sign_pdf(writer, output=destination)


class DraftExporter(Protocol):
    """The one signature every format exporter implements.

    Declared so the dispatch table in `LegalDraftEngine` and
    `NotarizationService` is typed (it was `dict[str, object]` with an
    `attr-defined` ignore on the call), and so a new exporter that quietly
    drops a parameter -- `options`, say, which carries the notarization
    attestation -- is a type error rather than a silently missing block in one
    format's output.
    """

    def export(
        self,
        template_name: str,
        sections: dict[str, str],
        output_path: Path,
        language: str = ...,
        options: "ExportOptions | None" = ...,
    ) -> Path: ...


class PdfDraftExporter:
    def export(
        self,
        template_name: str,
        sections: dict[str, str],
        output_path: Path,
        language: str = "english",
        options: ExportOptions | None = None,
    ) -> Path:
        options = options or ExportOptions()
        sections = _localized_sections(sections, language)
        script = _script_for(language)
        if not _SCRIPT_FONTS.get(script) and not _script_font_override(script):
            # Part 57: Ol Chiki (Santali) / Meetei Mayek (Manipuri) have no
            # usable font on this server -- fail loudly here rather than
            # silently emitting a PDF full of blank glyph boxes. DOCX/TXT
            # export for the same draft still succeed (see
            # `DocxDraftExporter`/`TxtDraftExporter` below, neither of which
            # needs server-side glyph rasterization).
            raise UnsupportedExportError(
                f"PDF export isn't available for '{language}' yet -- no font is installed for its script on "
                "this server. DOCX and TXT export are still available for this draft.",
                {"language": language, "script": script},
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        html_document = self._build_html(
            template_name, sections, layout_for(options, language), language, options
        )
        HTML = _html_renderer()
        render_started = time.perf_counter()
        document = self._render_document(HTML, html_document, options)

        def write_pdf(path: Path) -> None:
            if language == "hindi":
                from app.drafting.searchable_pdf import write_searchable_indic_pdf

                write_searchable_indic_pdf(document, path)
            else:
                document.write_pdf(str(path))

        if options.sign:
            unsigned_path = output_path.with_suffix(".unsigned.pdf")
            write_pdf(unsigned_path)
            try:
                _sign_pdf(unsigned_path, output_path, options)
            finally:
                unsigned_path.unlink(missing_ok=True)
        else:
            write_pdf(output_path)
        histograms.observe("pdf_render_duration_seconds", time.perf_counter() - render_started)
        return output_path

    def _page_count(
        self,
        template_name: str,
        sections: dict[str, str],
        level: dict[str, float] | None = None,
        language: str = "english",
        options: ExportOptions | None = None,
    ) -> int:
        html_document = self._build_html(
            template_name,
            sections,
            level or layout_for(options or ExportOptions(), language),
            language,
            options or ExportOptions(),
        )
        try:
            return len(
                self._render_document(
                    _html_renderer(), html_document, options or ExportOptions()
                ).pages
            )
        except UnsupportedExportError:
            raise
        except Exception:  # pragma: no cover  # noqa: BLE001 - a page-count PROBE only; an unrenderable probe falls back to 1 page and the real render reports the error
            log.warning("pdf_page_count_probe_failed", template_name=template_name)
            return 1

    @staticmethod
    def _render_document(HTML: Any, html_document: str, options: ExportOptions) -> Any:
        """Render with natural pagination only.

        A page break is never forced mid-document to reach a page count: that
        used to strand blank space at the foot of a page while the text
        carried on at the top of the next. Page count follows the content.
        """
        return HTML(string=html_document).render()

    @staticmethod
    def _paragraph_html(text: str) -> list[str]:
        parts = []
        for paragraph in _paragraph_blocks(text):
            lines = [_escape(line) for line in paragraph.splitlines()]
            numbered = bool(re.match(r"^\s*(?:\d+[.)]|[^\W\d_][)])\s+", paragraph))
            sub_clause = bool(re.match(r"^\s*\((?:[a-zA-Z]{1,4}|\d{1,2})\)\s+", paragraph))
            paragraph_class = (
                " class='sub-clause'"
                if sub_clause
                else " class='numbered-paragraph'"
                if numbered
                else ""
            )
            parts.append(f"<p{paragraph_class}>{'<br/>'.join(lines) or '&nbsp;'}</p>")
        return parts

    def _flowing_body_html(
        self,
        sections: dict[str, str],
        language: str,
        prepared_on: str = "",
        options: ExportOptions | None = None,
    ) -> list[str]:
        """Renders `sections` as one continuous flowing letter (see
        `advocate_register.FLOWING_LETTER_DRAFTS`'s own docstring for the
        real complaint this was confirmed against): Recipient/Subject as
        plain unheaded paragraphs, the letter body concatenated with no
        headings in `FLOWING_BODY_ORDER` (not dict order -- the headed
        layout's "Complainant Details before Introduction" is wrong for one
        continuous letter), Enclosures/Annexures still headed, and the
        signature as an unheaded closing block.
        """
        parts: list[str] = []
        sender, sections = split_sender_block(sections)
        if sender:
            # A letter opens with who it is from, not with a block floating
            # between the salutation and the facts.
            parts.append("<section class='document-section flowing-lead sender-block'>")
            parts.extend(self._paragraph_html(sender))
            parts.append("</section>")
        recipient = sections.get("Recipient") or sections.get("To")
        if recipient:
            parts.append("<section class='document-section flowing-lead'>")
            parts.extend(self._paragraph_html(recipient_block(recipient, language)))
            parts.append("</section>")
        if prepared_on:
            parts.extend(
                self._paragraph_html(f"{translated_heading('Date', language)}: {prepared_on}")
            )
        if "Subject" in sections:
            parts.append("<section class='document-section flowing-lead'>")
            parts.append(
                f"<p><strong>{_escape(translated_heading('Subject', language))}:</strong> "
                f"<strong>{_escape(sections['Subject'])}</strong></p>"
            )
            parts.append("</section>")

        items = letter_body_items(sections, language)
        if items:
            parts.append("<section class='document-section flowing-body'>")
            for _, text in items:
                parts.extend(self._paragraph_html(text))
            parts.append("</section>")

        if options and options.particulars:
            part_title = phrase(
                "particulars_table_header",
                language,
                "Particulars of Stolen Property / Incident Details:",
            )
            parts.append("<section class='document-section particulars-section'>")
            parts.append(f"<p><strong>{_escape(part_title)}</strong></p>")
            parts.append("<table class='particulars-summary-table'>")
            for key, val in options.particulars:
                parts.append(f"<tr><th>{_escape(key)}</th><td>{_escape(val)}</td></tr>")
            parts.append("</table></section>")

        for heading, content in sections.items():
            if heading in _SIGNATURE_HEADINGS:
                parts.append(
                    "<section class='document-section signature-section'><div class='signature-block'>"
                )
                parts.extend(self._paragraph_html(content))
                parts.append("</div></section>")

        for heading in FLOWING_KEEP_HEADING:
            if heading not in sections:
                continue
            parts.append("<section class='document-section'>")
            parts.append(
                f"<h2 class='heading'>{_escape(translated_heading(heading, language))}</h2>"
            )
            parts.append("<div>")
            parts.extend(self._paragraph_html(sections[heading]))
            parts.append("</div>")
            parts.append("</section>")

        if options and options.enclosures:
            enc_title = phrase(
                "enclosures_header", language, "Enclosures / List of Supporting Documents Attached:"
            )
            parts.append("<section class='document-section enclosures-section'>")
            parts.append(f"<p><strong>{_escape(enc_title)}</strong></p>")
            parts.append("<ol class='enclosures-list'>")
            for item in options.enclosures:
                parts.append(f"<li>{_escape(item)}</li>")
            parts.append("</ol></section>")

        if "Disclaimer" in sections:
            parts.append(f"<p class='disclaimer'>{_escape(sections['Disclaimer'])}</p>")
        return parts

    def _build_html(
        self,
        template_name: str,
        sections: dict[str, str],
        level: dict[str, float],
        language: str = "english",
        options: ExportOptions | None = None,
    ) -> str:
        disclaimer_size = max(8, level["body"] - 2)
        document_class = (
            "document-body contract-document" if "Signatures" in sections else "document-body"
        )
        if options and options.template_id == "divorce_petition":
            document_class += " divorce-document"
        stamp_space_html: list[str] = []
        if options and options.stamp_paper_mode:
            if options.stamp_paper_guide:
                stamp_space_html.append(
                    "<div class='stamp-paper-guide-box'>"
                    "<div class='stamp-guide-header'>[ TOP 4.3 INCHES RESERVED FOR NON-JUDICIAL E-STAMP CERTIFICATE ]</div>"
                    "<div class='stamp-guide-desc'>Alignment Guide: Load pre-purchased &#8377;100 / &#8377;500 e-Stamp sheet face-up in printer tray. Deed text starts below.</div>"
                    "<div class='stamp-guide-line'>&#9660; PLEASE WRITE OR TYPE BELOW THIS LINE &#9660;</div>"
                    "</div>"
                )
            else:
                stamp_space_html.append("<div class='stamp-paper-blank-spacer'></div>")
        body_parts: list[str] = [
            f"<main class='{document_class}'>",
            *stamp_space_html,
            f"<h1 class='title'>{_escape((sections.get('Title') or template_name).upper())}</h1>",
        ]
        if options and options.show_review_status and options.review_pending:
            body_parts.append(
                f"<p class='review-status'>{_escape(options.review_label or 'Draft - review pending')}</p>"
            )
        if options and options.include_overview and options.overview_rows:
            body_parts.append("<table class='agreement-overview'>")
            for label, value in options.overview_rows:
                body_parts.append(f"<tr><th>{_escape(label)}</th><td>{_escape(value)}</td></tr>")
            body_parts.append("</table>")
        if options and options.flowing_letter:
            body_parts.extend(
                self._flowing_body_html(sections, language, options.generated_on, options)
            )
        else:
            agreement_terms_started = False
            for heading, text in sections.items():
                if heading == "Title":
                    continue
                if heading == "Disclaimer":
                    body_parts.append(f"<p class='disclaimer'>{_escape(text)}</p>")
                    continue
                if heading == "Index":
                    body_parts.append("<section class='document-section court-index'>")
                    body_parts.extend(self._paragraph_html(text))
                    body_parts.append("</section>")
                    continue
                if heading == "List of Dates":
                    body_parts.append(
                        "<section class='document-section court-list-of-dates' style='page-break-after: always; break-after: page;'>"
                    )
                    body_parts.extend(self._paragraph_html(text))
                    body_parts.append("</section>")
                    continue
                if heading == "Supporting Affidavit":
                    body_parts.append(
                        "<section class='document-section supporting-affidavit' style='page-break-before: always; break-before: page;'>"
                    )
                    body_parts.extend(self._paragraph_html(text))
                    body_parts.append("</section>")
                    continue
                cause_parts = text.split("\n\n") if heading == "Cause Title" else []
                if len(cause_parts) == 3 and "\n" not in cause_parts[1].strip():
                    # Court cause title: petitioner block, centred "versus",
                    # respondent block -- no "Cause Title" caption, as on a
                    # filed pleading.
                    body_parts.append("<section class='document-section cause-title'>")
                    body_parts.extend(self._paragraph_html(cause_parts[0]))
                    body_parts.append(
                        f"<p class='cause-versus'>{_escape(cause_parts[1].strip())}</p>"
                    )
                    body_parts.extend(self._paragraph_html(cause_parts[2]))
                    body_parts.append("</section>")
                    continue
                # Part 53/56: the closing block (Place/Date, complementary
                # close, signatory name/designator -- see
                # `LegalDraftEngine._closing_block`) is right-aligned, matching
                # how a real signed legal letter is laid out and reusing the
                # exact same "which section gets this treatment" rule the DOCX
                # exporter applies (`heading in _SIGNATURE_HEADINGS`), not a
                # second, separately-maintained check.
                is_signature = heading in _SIGNATURE_HEADINGS
                section_classes = (
                    "document-section signature-section"
                    if is_signature or heading == "Signatures"
                    else "document-section"
                )
                if heading == "Prayer":
                    section_classes += " prayer-section"
                section_class = " class='signature-block'" if is_signature else ""
                body_parts.append(f"<section class='{section_classes}'>")
                traditional = "Signatures" in sections
                clause_section = traditional and heading in {
                    "Terms and Conditions",
                    "Term and Termination",
                    "Governing Law and Jurisdiction",
                }
                if clause_section:
                    from app.drafting.agreement_layout import traditional_clause_text
                    from app.drafting.workflow_localization import workflow_text

                    text = traditional_clause_text(text, language)
                    if not agreement_terms_started:
                        body_parts.append(
                            f"<h2 class='heading'>{_escape(workflow_text('agreement_terms_intro', language))}</h2>"
                        )
                        agreement_terms_started = True
                formal_parties = (
                    heading == "Parties"
                    and "Signatures" in sections
                    and language in {"english", "hinglish"}
                )
                if formal_parties:
                    paragraphs = text.split("\n\n")
                    if re.search(r"by and between|entered into", paragraphs[0], re.IGNORECASE):
                        intro = paragraphs[0]
                        text = "\n\n".join(paragraphs[1:])
                    else:
                        # The model opened straight with the first party; supply the
                        # standard (fact-free) opening so "BETWEEN" never splits the parties.
                        intro = (
                            "This Agreement is made and entered into on this ______ day of "
                            "____________, by and between:"
                        )
                    body_parts.extend(self._paragraph_html(intro))
                    body_parts.append("<h2 class='heading parties-heading'>BETWEEN</h2>")
                    text = re.sub(
                        r"(?m)^([A-Z][A-Z .'&-]{2,}?)(?=,| residing| \()",
                        lambda m: f"\x00{m[1]}\x01",
                        text,
                    )
                elif not (
                    clause_section or (traditional and heading in {"Recitals", "Signatures"})
                ):
                    body_parts.append(
                        f"<h2 class='heading'>{_escape(translated_heading(heading, language, options.template_id if options else ''))}</h2>"
                    )
                body_parts.append(f"<div{section_class}>")
                if traditional and heading == "Recitals" and not re.search(r"[.!?।۔]", text):
                    from app.drafting.workflow_localization import workflow_text

                    text = workflow_text("premises_statement", language).format(
                        address=text.strip()
                    )
                signature_parts = (
                    text.split("\n\n")
                    if (
                        heading == "Signatures"
                        or (
                            heading == "Signature Block"
                            and options
                            and options.template_id == "divorce_petition"
                        )
                    )
                    else []
                )
                if len(signature_parts) == 3:
                    body_parts.extend(self._paragraph_html(signature_parts[0]))
                    body_parts.append("<table class='contract-signatures'><tr>")
                    for signatory in signature_parts[1:]:
                        body_parts.append("<td>")
                        body_parts.extend(self._paragraph_html(signatory))
                        body_parts.append("</td>")
                    body_parts.append("</tr></table>")
                else:
                    body_parts.extend(self._paragraph_html(text))
                body_parts.append("</div>")
                body_parts.append("</section>")
        witness = _witness_labels(language, sections)
        if witness:
            heading_label, signature_label, name_label, address_label = witness
            body_parts.append(
                f"<section class='document-section witness-block'><p><strong>{_escape(heading_label)}</strong></p>"
                "<table class='contract-signatures'><tr>"
                + "".join(
                    f"<td><p>{number}. {_escape(signature_label)}: ____________<br/>"
                    f"{_escape(name_label)}: ____________<br/>{_escape(address_label)}: ____________</p></td>"
                    for number in (1, 2)
                )
                + "</tr></table></section>"
            )
        if options and options.signature_image_path and _SIGNATURE_HEADINGS.intersection(sections):
            signature_uri = _file_data_uri(options.signature_image_path)
            body_parts.append(
                f"<img class='signature-image' src='{signature_uri}' alt='Digital signature' />"
            )
        if options and options.notarization:
            body_parts.append(_notarization_block_html(options.notarization, language))
        if options and options.acknowledgement_box:
            ack_header = phrase(
                "office_acknowledgement_header",
                language,
                "FOR POLICE STATION / OFFICE USE ONLY (ACKNOWLEDGEMENT)",
            )
            ack_date = phrase("ack_date_receipt", language, "Date of Receipt")
            ack_time = phrase("ack_time", language, "Time")
            ack_gd = phrase("ack_gd_entry", language, "GD / Daily Diary (DD) Entry No.")
            ack_fir = phrase("ack_fir_no", language, "FIR No. (if registered)")
            ack_officer = phrase("ack_officer_rank", language, "Name & Rank of Receiving Officer")
            ack_seal = phrase(
                "ack_officer_sign_seal",
                language,
                "Signature of Receiving Officer & Police Station Seal",
            )
            body_parts.append(
                f"<div class='office-acknowledgement-box'>"
                f"<div class='ack-header'>{_escape(ack_header)}</div>"
                f"<table class='ack-table'>"
                f"<tr><td><strong>{_escape(ack_date)}:</strong> ____/____/202__</td><td><strong>{_escape(ack_time)}:</strong> ____:____ AM/PM</td></tr>"
                f"<tr><td><strong>{_escape(ack_gd)}:</strong> _______________________</td><td><strong>{_escape(ack_fir)}:</strong> _______________________</td></tr>"
                f"<tr><td colspan='2'><strong>{_escape(ack_officer)}:</strong> ________________________________________________</td></tr>"
                f"<tr><td colspan='2'><strong>{_escape(ack_seal)}:</strong> _____________________________________</td></tr>"
                f"</table>"
                f"</div>"
            )
        body_parts.append("</main>")
        body_html = "\n".join(body_parts).replace("\x00", "<strong>").replace("\x01", "</strong>")
        if "Signatures" in sections:
            body_html = body_html.replace("<p>AND</p>", "<p class='party-connector'>AND</p>")

        # Part 57: Urdu/Sindhi/Kashmiri need right-to-left layout -- the
        # signature block mirrors to the LEFT under RTL (matching where a
        # signature conventionally sits relative to body text direction),
        # everything else mirrors via the single `direction: rtl` on `body`
        # (Pango/WeasyPrint handles paragraph-level bidi reordering).
        rtl = _is_rtl(language)
        html_dir_attr = ' dir="rtl"' if rtl else ""
        body_text_align = "right" if rtl else "left"
        signature_text_align = "left" if rtl else "right"

        return f"""<!DOCTYPE html>
<html lang="{_html_lang(language)}"{html_dir_attr}>
<head>
<meta charset="utf-8">
<style>
{_font_face_css(language)}
@page {{
  size: A4;
  margin: {level["margin_v"]}in {level["margin_h"]}in;
  /* Layout simplification: the running header used to repeat the template
     name in a small 8pt font at the top of every page, ABOVE the document's
     own centered h1.title (the same name, in the real heading size) -- two
     headings on one page, reported live as clutter. Previously shown for
     every category except the 9 FLOWING_LETTER_DRAFTS templates (see
     advocate_register.py's module docstring); now suppressed everywhere, so
     h1.title is the one heading a reader sees. include_header_footer still
     governs the bottom page-number footer below, unaffected. */
  @top-center {{ content: ''; font-size: 9pt; color: #555; letter-spacing: 0.3pt; }}
  @bottom-center {{ content: ''; }}
}}
body {{
  font-family: '{_FONT_FAMILY}', {'"Times New Roman", "Liberation Serif", "Noto Serif", serif' if _script_for(language) == "latin" else "sans-serif"};
  font-size: {level["body"]}pt;
  line-height: {level["leading_ratio"]};
  color: #000;
  margin: 0;
  direction: {"rtl" if rtl else "ltr"};
}}
.document-body {{ display: block; }}
.review-status {{ text-align: center; font-size: 9pt; color: #555; }}
h1.title {{
  text-align: center;
  font-size: {level["title"]}pt;
  font-weight: 700;
  margin: 0 0 18pt 0;
  text-decoration: {"underline" if language in {"english", "hinglish"} else "none"};
  {"" if language in {"english", "hinglish"} else "display: table; margin-left: auto; margin-right: auto; padding-bottom: 3pt; border-bottom: 0.75pt solid #000;"}
}}
h2.heading {{
  font-size: {level["heading"]}pt;
  font-weight: 700;
  margin: {level["heading_gap"]}pt 0 3pt 0;
  padding-bottom: 1pt;
  break-after: avoid;
}}
p {{
  margin: 0 0 {level["para_gap"]}pt 0;
  text-align: {"right" if rtl else "justify"};
  hyphens: manual;
  text-indent: 0;
  orphans: 2;
  widows: 2;
}}
/* Short, line-broken blocks (addressee, party details, signature) read as
   ragged text, never stretched. */
.flowing-lead p, .cause-title p, .contract-signatures p, .disclaimer, .review-status {{
  text-align: {body_text_align};
}}
.signature-block p {{ text-align: {signature_text_align}; }}
.parties-heading {{ text-align: center; }}
.party-connector {{ text-align: center; }}
.cause-title {{ margin-bottom: 12pt; }}
p.cause-versus {{ text-align: center; font-style: italic; margin: 2pt 0 {level["para_gap"]}pt 0; }}
.numbered-paragraph {{ {"padding-right" if rtl else "padding-left"}: 1.6em; text-indent: -1.6em; }}
.sub-clause {{ {"margin-right" if rtl else "margin-left"}: 2.2em; {"padding-right" if rtl else "padding-left"}: 1.8em; text-indent: -1.8em; }}
.contract-signatures {{ width: 100%; table-layout: fixed; border-collapse: collapse; break-inside: avoid; }}
.contract-signatures td {{ width: 50%; vertical-align: top; padding: 8pt 10pt 0 0; }}
.contract-signatures p {{ text-align: {"right" if rtl else "left"}; }}
/* PAGINATION. Content flows naturally; the only keep-together rules are the
   ones that stop a page looking broken, and each is small enough that it can
   never push a large block to the next page and leave a gap behind:
     - a heading never sits alone at the foot of a page;
     - the signature/closing block (a few lines) stays whole, and the final
       body paragraph travels with it so the signature is never alone on a
       page;
     - widows/orphans (above) stop single stranded lines.
   Prayer, facts and clauses may split across pages like any long text. */
h2.heading + div p:first-child {{ break-before: avoid; }}
.signature-section, .witness-block {{ break-inside: avoid; margin-top: 12pt; }}
.signature-section + .witness-block {{ break-before: avoid; }}
.document-section:nth-last-of-type(2) p:last-child {{ break-after: avoid; }}
.flowing-body p:last-child {{ break-after: avoid; }}
.agreement-overview {{ width: 100%; border-collapse: collapse; margin-bottom: 12pt; font-size: 10.5pt; }}
.agreement-overview th, .agreement-overview td {{ border-bottom: 0.5pt solid #ddd; padding: 3pt 6pt; text-align: {body_text_align}; vertical-align: top; }}
.agreement-overview th {{ width: 35%; font-weight: 700; }}
.signature-image {{ display: block; width: 1.6in; max-height: 0.7in; object-fit: contain; margin-left: {"0" if rtl else "auto"}; margin-right: {"auto" if rtl else "0"}; }}
.stamp-paper-blank-spacer {{ height: 4.3in; margin-bottom: 12pt; }}
.stamp-paper-guide-box {{ box-sizing: border-box; height: 4.3in; border: 1.5pt dashed #888; background-color: #fafafa; margin-bottom: 16pt; padding: 12pt; text-align: center; color: #555; break-inside: avoid; }}
.stamp-guide-header {{ font-size: 10pt; font-weight: 700; color: #333; letter-spacing: 0.5pt; margin-top: 1.2in; }}
.stamp-guide-desc {{ font-size: 8.5pt; color: #666; margin-top: 6pt; line-height: 1.3; }}
.stamp-guide-line {{ font-size: 8.5pt; font-weight: 700; color: #444; margin-top: 18pt; border-top: 1pt dashed #777; padding-top: 6pt; display: inline-block; width: 90%; }}
.watermark-text {{ position: fixed; top: 4.2in; left: 0; width: 100%; text-align: center; white-space: nowrap; color: #c8c8c8; opacity: 0.14; font-size: 36pt; font-weight: bold; letter-spacing: 4pt; transform: rotate(-35deg); z-index: -1; }}
.watermark {{ position: fixed; top: 2.7in; left: 1.7in; width: 4.5in; opacity: 0.16; transform: rotate(-35deg); z-index: -1; }}
.watermark img {{ width: 100%; }}
.notarization-block {{
  break-inside: avoid;
  border: 1pt solid #222;
  padding: 14pt 16pt;
  margin-top: {level["heading_gap"]}pt;
}}
.notarization-block h2 {{ font-size: {level["heading"]}pt; margin: 0 0 8pt 0; text-align: center; }}
.notarization-block .row {{ margin: 0 0 4pt 0; text-align: left; }}
.notarization-block .hash {{ font-size: 8pt; word-break: break-all; }}
.notarization-qr {{ text-align: center; margin-top: 10pt; }}
.notarization-qr svg {{ width: 132px; height: 132px; }}
.notarization-caption {{ font-size: 8pt; text-align: center; margin-top: 6pt; color: #333; }}
p.disclaimer {{
  font-size: {disclaimer_size}pt;
  font-style: italic;
  margin-top: {level["heading_gap"]}pt;
  text-align: left;
}}
.particulars-summary-table {{ width: 100%; border-collapse: collapse; margin: 8pt 0 12pt 0; font-size: 10.5pt; }}
.particulars-summary-table th, .particulars-summary-table td {{ border: 1pt solid #444; padding: 4pt 8pt; text-align: left; vertical-align: top; }}
.particulars-summary-table th {{ width: 35%; font-weight: 700; background-color: #f7f7f7; }}

.enclosures-section {{ margin-top: 10pt; break-inside: avoid; }}
.enclosures-list {{ margin: 4pt 0 8pt 18pt; padding: 0; }}
.enclosures-list li {{ margin-bottom: 3pt; font-size: 10.5pt; }}

.office-acknowledgement-box {{ box-sizing: border-box; border: 1.5pt dashed #444; background-color: #fbfbfb; margin-top: 14pt; padding: 8pt 10pt; break-inside: avoid; }}
.ack-header {{ font-size: 9.5pt; font-weight: 700; letter-spacing: 0.5pt; text-align: center; margin-bottom: 6pt; color: #222; border-bottom: 1pt solid #bbb; padding-bottom: 3pt; }}
.ack-table {{ width: 100%; border-collapse: collapse; font-size: 9pt; }}
.ack-table td {{ padding: 3pt 4pt; vertical-align: middle; }}
</style>
</head>
<body>
{"<div class='watermark'><img src='" + _file_data_uri(options.watermark_image_path) + "' alt='' /></div>" if options and options.watermark and options.watermark_image_path else "<div class='watermark-text'>" + _escape(options.watermark_text) + "</div>" if options and options.watermark and options.watermark_text else ""}
{body_html}
</body>
</html>"""


class DocxDraftExporter:
    def export(
        self,
        template_name: str,
        sections: dict[str, str],
        output_path: Path,
        language: str = "english",
        options: ExportOptions | None = None,
    ) -> Path:
        options = options or ExportOptions()
        sections = _localized_sections(sections, language)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Part 56: shares the same fixed `_LAYOUT` the PDF exporter uses, so
        # both formats stay visually consistent (export parity) at every
        # document length.
        level = layout_for(options, language)
        # Part 57: the font NAME is now routed per script (see
        # `_docx_font_name`) instead of hardcoded "Nirmala UI" -- unlike the
        # PDF exporter, this works even for Ol Chiki/Meetei Mayek (no server-
        # side font needed; Word/LibreOffice substitutes at open time on
        # whatever machine actually displays the document).
        font_name = _docx_font_name(language)
        rtl = _is_rtl(language)

        document_factory, _qn, Inches, Pt = _docx()
        document = document_factory()
        style = document.styles["Normal"]
        style.font.name = font_name
        style.font.size = Pt(level["body"])

        section = document.sections[0]
        section.top_margin = Inches(level["margin_v"])
        section.bottom_margin = Inches(level["margin_v"])
        section.left_margin = Inches(level["margin_h"])
        section.right_margin = Inches(level["margin_h"])
        section.header_distance = Inches(0.2)
        section.footer_distance = Inches(0.22)
        section.different_first_page_header_footer = False
        # No running header or page numbering: a typed advocate's draft carries
        # neither (see the matching PDF `@page` margin boxes, left empty).
        if options.watermark and options.watermark_image_path:
            header = section.header
            header.paragraphs[0].alignment = 1
            header.paragraphs[0].add_run().add_picture(
                options.watermark_image_path, width=Inches(5.5)
            )

        if options.stamp_paper_mode:
            if options.stamp_paper_guide:
                guide_p = document.add_paragraph(
                    "[ TOP 4.3 INCHES RESERVED FOR NON-JUDICIAL E-STAMP PAPER ]"
                )
                guide_p.alignment = 1
                guide_p.paragraph_format.space_before = Pt(72)
                guide_p.paragraph_format.space_after = Pt(210)
            else:
                spacer = document.add_paragraph()
                spacer.paragraph_format.space_before = Pt(280)

        title = document.add_heading((sections.get("Title") or template_name).upper(), level=1)
        title.alignment = 1  # WD_ALIGN_PARAGRAPH.CENTER
        title.paragraph_format.space_after = Pt(12)
        if rtl:
            _set_rtl(title)
        for run in title.runs:
            run.font.name = font_name
            run.font.size = Pt(level["title"])

        if options.show_review_status and options.review_pending:
            review = document.add_paragraph(options.review_label or "Draft - review pending")
            review.alignment = 1
            for run in review.runs:
                run.font.size = Pt(9)

        if options.include_overview and options.overview_rows:
            table = document.add_table(rows=0, cols=2)
            for label, value in options.overview_rows:
                cells = table.add_row().cells
                cells[0].text = label
                cells[1].text = value
                for cell in cells:
                    for paragraph in cell.paragraphs:
                        if rtl:
                            _set_rtl(paragraph)
                        for run in paragraph.runs:
                            run.font.name = font_name
                            run.font.size = Pt(10.5)
        if options.flowing_letter:
            self._flowing_body_docx(
                document, sections, language, font_name, level, rtl, options.generated_on
            )

        for heading, text in sections.items() if not options.flowing_letter else ():
            if heading == "Title":
                continue
            if heading == "Disclaimer":
                note = document.add_paragraph(text)
                if rtl:
                    _set_rtl(note)
                for run in note.runs:
                    run.font.name = font_name
                    run.font.size = Pt(max(8, level["body"] - 2))
                    run.italic = True
                continue
            # Part 53 "Professional Layout Audit": the closing block --
            # Place/Date, the complementary close, and the signatory's own
            # name/designator (see `LegalDraftEngine._closing_block`) --
            # sits right-aligned near the page's right margin, matching how
            # a real signed legal letter is laid out (and how a human would
            # naturally leave room for a physical signature). No other
            # section's heading is affected. Alignment value `0` is
            # `WD_ALIGN_PARAGRAPH.LEFT`, `2` is `WD_ALIGN_PARAGRAPH.RIGHT`,
            # `3` is `WD_ALIGN_PARAGRAPH.JUSTIFY` -- referenced by raw int
            # here to match this file's existing convention (`title.
            # alignment = 1` above uses `WD_ALIGN_PARAGRAPH.CENTER` the same
            # way) rather than introducing a new import style partway
            # through the file. Part 56: every other section's body
            # paragraphs are justified (matching the PDF exporter's
            # `text-align: justify`), not left, for consistent professional
            # typography across export formats. Part 57: under RTL, the
            # signature block mirrors to the LEFT and body text aligns RIGHT
            # instead of JUSTIFY -- matching the PDF exporter's own RTL
            # handling (`_build_html`'s `signature_text_align`/
            # `body_text_align`).
            is_signature = heading in _SIGNATURE_HEADINGS
            if rtl:
                heading_alignment = 0 if is_signature else None
                paragraph_alignment = 0 if is_signature else 2
            else:
                heading_alignment = 2 if is_signature else None
                paragraph_alignment = 2 if is_signature else 3  # justified body
            section_heading = document.add_heading(
                translated_heading(heading, language, options.template_id), level=2
            )
            if heading_alignment is not None:
                section_heading.alignment = heading_alignment
            if rtl:
                _set_rtl(section_heading)
            for run in section_heading.runs:
                run.font.name = font_name
                run.font.size = Pt(level["heading"])
                run.bold = True
            signature_parts = (
                text.split("\n\n")
                if (
                    heading == "Signatures"
                    or (heading == "Signature Block" and options.template_id == "divorce_petition")
                )
                else []
            )
            if len(signature_parts) == 3:
                self._add_paragraphs(
                    document,
                    signature_parts[0],
                    font_name=font_name,
                    size=Pt(level["body"]),
                    rtl=rtl,
                    alignment=2 if rtl else 0,
                )
                table = document.add_table(rows=1, cols=2)
                for cell, signatory in zip(table.rows[0].cells, signature_parts[1:], strict=True):
                    cell.text = signatory
                    for paragraph in cell.paragraphs:
                        paragraph.alignment = 2 if rtl else 0
                        if rtl:
                            _set_rtl(paragraph)
                        for run in paragraph.runs:
                            run.font.name = font_name
                            run.font.size = Pt(level["body"])
                continue
            for paragraph_text in _paragraph_blocks(text):
                paragraph = document.add_paragraph()
                paragraph.alignment = paragraph_alignment
                paragraph.paragraph_format.space_after = Pt(level["para_gap"])
                if re.match(r"^\s*\((?:[a-zA-Z]{1,4}|\d{1,2})\)\s+", paragraph_text):
                    if rtl:
                        paragraph.paragraph_format.right_indent = Inches(0.9)
                    else:
                        paragraph.paragraph_format.left_indent = Inches(0.9)
                    paragraph.paragraph_format.first_line_indent = Inches(-0.35)
                    paragraph.paragraph_format.keep_together = True
                elif re.match(r"^\s*(?:\d+[.)]|[^\W\d_][)])\s+", paragraph_text):
                    if rtl:
                        paragraph.paragraph_format.right_indent = Inches(0.25)
                    else:
                        paragraph.paragraph_format.left_indent = Inches(0.25)
                    paragraph.paragraph_format.first_line_indent = Inches(-0.25)
                    paragraph.paragraph_format.keep_together = True
                if rtl:
                    _set_rtl(paragraph)
                lines = paragraph_text.splitlines() or [""]
                run = paragraph.add_run(lines[0])
                run.font.name = font_name
                run.font.size = Pt(level["body"])
                for line in lines[1:]:
                    run.add_break()
                    run.add_text(line)
        if options.watermark and options.watermark_text and not options.watermark_image_path:
            footer = section.footer
            footer.paragraphs[0].alignment = 1
            footer.paragraphs[0].add_run(f" · {options.watermark_text}")
        witness = _witness_labels(language, sections)
        if witness:
            heading_label, signature_label, name_label, address_label = witness
            self._add_paragraphs(
                document,
                heading_label,
                font_name=font_name,
                size=Pt(level["body"]),
                rtl=rtl,
                alignment=2 if rtl else 0,
            )
            for number in (1, 2):
                self._add_paragraphs(
                    document,
                    f"{number}. {signature_label}: ____________\n{name_label}: ____________\n{address_label}: ____________",
                    font_name=font_name,
                    size=Pt(level["body"]),
                    rtl=rtl,
                    alignment=2 if rtl else 0,
                )
        if options.signature_image_path and _SIGNATURE_HEADINGS.intersection(sections):
            signature_paragraph = document.add_paragraph()
            signature_paragraph.alignment = 0 if rtl else 2
            signature_paragraph.add_run().add_picture(
                options.signature_image_path, width=Inches(1.6)
            )
        if options.notarization:
            attestation_title, attestation_rows = _notarization_rows(options.notarization, language)
            block_heading = document.add_heading(attestation_title, level=2)
            block_heading.alignment = 1
            if rtl:
                _set_rtl(block_heading)
            for run in block_heading.runs:
                run.font.name = font_name
                run.font.size = Pt(level["heading"])
            for label, value in attestation_rows:
                row_paragraph = document.add_paragraph()
                row_paragraph.alignment = 0
                if rtl:
                    _set_rtl(row_paragraph)
                label_run = row_paragraph.add_run(f"{label}: ")
                label_run.bold = True
                value_run = row_paragraph.add_run(value)
                for run in (label_run, value_run):
                    run.font.name = font_name
                    run.font.size = Pt(max(8, level["body"] - 1))
        document.save(str(output_path))
        return output_path

    @staticmethod
    def _add_paragraphs(
        document: Any, text: str, *, font_name: str, size: Any, rtl: bool, alignment: int
    ) -> None:
        for paragraph_text in _paragraph_blocks(text):
            paragraph = document.add_paragraph()
            paragraph.alignment = alignment
            if rtl:
                _set_rtl(paragraph)
            lines = paragraph_text.splitlines() or [""]
            run = paragraph.add_run(lines[0])
            run.font.name = font_name
            run.font.size = size
            for line in lines[1:]:
                run.add_break()
                run.add_text(line)

    def _flowing_body_docx(
        self,
        document: Any,
        sections: dict[str, str],
        language: str,
        font_name: str,
        level: dict[str, float],
        rtl: bool,
        prepared_on: str = "",
    ) -> None:
        """DOCX equivalent of `PdfDraftExporter._flowing_body_html` -- see
        that method and `advocate_register.FLOWING_LETTER_DRAFTS`'s
        docstring for what this renders and why. Adds paragraphs directly to
        `document`; the title has already been added by the caller.
        """
        _, _, _, Pt = _docx()
        body_align = 2 if rtl else 0
        justified_align = 2 if rtl else 3

        sender, sections = split_sender_block(sections)
        if sender:
            self._add_paragraphs(
                document,
                sender,
                font_name=font_name,
                size=Pt(level["body"]),
                rtl=rtl,
                alignment=body_align,
            )

        recipient = sections.get("Recipient") or sections.get("To")
        if recipient:
            self._add_paragraphs(
                document,
                recipient_block(recipient, language),
                font_name=font_name,
                size=Pt(level["body"]),
                rtl=rtl,
                alignment=body_align,
            )
        if prepared_on:
            self._add_paragraphs(
                document,
                f"{translated_heading('Date', language)}: {prepared_on}",
                font_name=font_name,
                size=Pt(level["body"]),
                rtl=rtl,
                alignment=body_align,
            )
        if "Subject" in sections:
            paragraph = document.add_paragraph()
            paragraph.alignment = body_align
            if rtl:
                _set_rtl(paragraph)
            label_run = paragraph.add_run(f"{translated_heading('Subject', language)}: ")
            label_run.bold = True
            label_run.font.name = font_name
            label_run.font.size = Pt(level["body"])
            value_run = paragraph.add_run(sections["Subject"])
            value_run.bold = True
            value_run.font.name = font_name
            value_run.font.size = Pt(level["body"])

        for _, text in letter_body_items(sections, language):
            self._add_paragraphs(
                document,
                text,
                font_name=font_name,
                size=Pt(level["body"]),
                rtl=rtl,
                alignment=justified_align,
            )

        signature_align = 0 if rtl else 2
        for heading, content in sections.items():
            if heading in _SIGNATURE_HEADINGS:
                self._add_paragraphs(
                    document,
                    content,
                    font_name=font_name,
                    size=Pt(level["body"]),
                    rtl=rtl,
                    alignment=signature_align,
                )

        for heading in FLOWING_KEEP_HEADING:
            if heading not in sections:
                continue
            section_heading = document.add_heading(translated_heading(heading, language), level=2)
            if rtl:
                _set_rtl(section_heading)
            for run in section_heading.runs:
                run.font.name = font_name
                run.font.size = Pt(level["heading"])
            self._add_paragraphs(
                document,
                sections[heading],
                font_name=font_name,
                size=Pt(level["body"]),
                rtl=rtl,
                alignment=body_align,
            )

        if "Disclaimer" in sections:
            note = document.add_paragraph(sections["Disclaimer"])
            if rtl:
                _set_rtl(note)
            for run in note.runs:
                run.font.name = font_name
                run.font.size = Pt(max(8, level["body"] - 2))
                run.italic = True


class TxtDraftExporter:
    def export(
        self,
        template_name: str,
        sections: dict[str, str],
        output_path: Path,
        language: str = "english",
        options: ExportOptions | None = None,
    ) -> Path:
        sections = _localized_sections(sections, language)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [template_name, ""]
        if options and options.flowing_letter:
            if "Recipient" in sections:
                lines.extend([f"{_recipient_label(language)},\n{sections['Recipient']}", ""])
            if "Subject" in sections:
                lines.extend(
                    [f"{translated_heading('Subject', language)}: {sections['Subject']}", ""]
                )
            body_headings = [heading for heading in FLOWING_BODY_ORDER if heading in sections]
            handled = (
                set(FLOWING_LEAD_HEADINGS)
                | set(body_headings)
                | set(FLOWING_KEEP_HEADING)
                | _SIGNATURE_HEADINGS
            )
            body_headings += [
                heading
                for heading in sections
                if heading not in handled and heading != "Disclaimer"
            ]
            for heading in body_headings:
                lines.extend([sections[heading], ""])
            for heading in FLOWING_KEEP_HEADING:
                if heading in sections:
                    lines.extend([translated_heading(heading, language), sections[heading], ""])
            for heading, text in sections.items():
                if heading in _SIGNATURE_HEADINGS:
                    lines.extend([text, ""])
            if "Disclaimer" in sections:
                lines.extend([sections["Disclaimer"], ""])
        else:
            for heading, text in sections.items():
                display_heading = translated_heading(heading, language)
                lines.extend([display_heading, text, ""])
        if options and options.notarization:
            lines.extend(_notarization_block_text(options.notarization, language))
            lines.append("")
        output_path.write_text("\n".join(lines), encoding="utf-8")
        return output_path


# RTF, like DOCX, doesn't need server-side glyph rasterization the way the PDF
# exporter does -- a reader (Word/LibreOffice) shapes complex scripts itself
# when the file is opened, so this is hand-rolled RTF markup (control words +
# `\uN` Unicode escapes) rather than a dependency on any RTF-writing library.
# Reuses the same `_LAYOUT`, `_docx_font_name`/`_is_rtl` (script/RTL routing),
# and `_SIGNATURE_HEADINGS` this file already applies to DOCX, so RTF gets the
# same script coverage and layout rules for free.
class RtfDraftExporter:
    def export(
        self,
        template_name: str,
        sections: dict[str, str],
        output_path: Path,
        language: str = "english",
        options: ExportOptions | None = None,
    ) -> Path:
        # Pre-existing crash: unlike `PdfDraftExporter`/`DocxDraftExporter`,
        # this exporter dereferenced `options.document_version` without
        # ever defaulting `options`, so every RTF export made with the
        # documented default signature (`options=None`) died with an
        # AttributeError before writing a single byte.
        options = options or ExportOptions()
        sections = _localized_sections(sections, language)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        level = layout_for(options, language)
        font_name = _docx_font_name(language)
        rtl = _is_rtl(language)
        par_dir = "\\rtlpar" if rtl else ""
        margin_l = round(level["margin_h"] * 1440)
        margin_t = round(level["margin_v"] * 1440)

        parts: list[str] = [
            "{\\rtf1\\ansi\\ansicpg1252\\deff0",
            f"{{\\fonttbl{{\\f0 {font_name};}}}}",
            f"\\margl{margin_l}\\margr{margin_l}\\margt{margin_t}\\margb{margin_t}",
            (
                f"\\pard{par_dir}\\qc\\b\\fs{round(level['title'] * 2)} "
                f"{_rtf_escape(template_name.upper())}\\b0\\par"
            ),
        ]

        render_items: list[tuple[str | None, str, bool]] = []
        if options.flowing_letter:
            if "Recipient" in sections:
                render_items.append(
                    (
                        None,
                        f"{_recipient_label(language)},\n{sections['Recipient']}",
                        False,
                    )
                )
            if "Subject" in sections:
                render_items.append(
                    (
                        None,
                        f"{translated_heading('Subject', language)}: {sections['Subject']}",
                        False,
                    )
                )
            body_headings = [heading for heading in FLOWING_BODY_ORDER if heading in sections]
            handled = (
                set(FLOWING_LEAD_HEADINGS)
                | set(body_headings)
                | set(FLOWING_KEEP_HEADING)
                | _SIGNATURE_HEADINGS
            )
            body_headings += [
                heading
                for heading in sections
                if heading not in handled and heading != "Disclaimer"
            ]
            render_items.extend((None, sections[heading], False) for heading in body_headings)
            render_items.extend(
                (heading, sections[heading], False)
                for heading in FLOWING_KEEP_HEADING
                if heading in sections
            )
            render_items.extend(
                (None, text, True)
                for heading, text in sections.items()
                if heading in _SIGNATURE_HEADINGS
            )
            if "Disclaimer" in sections:
                render_items.append(("Disclaimer", sections["Disclaimer"], False))
        else:
            render_items = [
                (heading, text, heading in _SIGNATURE_HEADINGS)
                for heading, text in sections.items()
            ]

        for heading, text, is_signature in render_items:
            if heading == "Disclaimer":
                size = round(max(8, level["body"] - 2) * 2)
                parts.append(f"\\pard{par_dir}\\ql\\i\\fs{size} {_rtf_escape(text)}\\i0\\par")
                continue
            if heading is not None:
                heading_align = (
                    "\\qr"
                    if (is_signature and not rtl)
                    else "\\ql"
                    if (is_signature and rtl)
                    else ""
                )
                parts.append(
                    f"\\pard{par_dir}{heading_align}\\b\\fs{round(level['heading'] * 2)} "
                    f"{_rtf_escape(translated_heading(heading, language))}\\b0\\par"
                )
            if rtl:
                body_align = "\\ql" if is_signature else "\\qr"
            else:
                body_align = "\\qr" if is_signature else "\\ql"
            for paragraph in text.split("\n\n") or [""]:
                lines = paragraph.splitlines() or [""]
                joined = "\\line ".join(_rtf_escape(line) for line in lines)
                parts.append(
                    f"\\pard{par_dir}{body_align}\\fs{round(level['body'] * 2)} {joined}\\par"
                )

        if options.notarization:
            attestation_title, attestation_rows = _notarization_rows(options.notarization, language)
            parts.append(
                f"\\pard{par_dir}\\qc\\b\\fs{round(level['heading'] * 2)} "
                f"{_rtf_escape(attestation_title)}\\b0\\par"
            )
            attestation_size = round(max(8, level["body"] - 1) * 2)
            for label, value in attestation_rows:
                parts.append(
                    f"\\pard{par_dir}\\ql\\fs{attestation_size} \\b {_rtf_escape(label)}: \\b0 "
                    f"{_rtf_escape(value)}\\par"
                )
        parts.append("}")
        output_path.write_text("\n".join(parts), encoding="ascii")
        return output_path


def _rtf_escape(text: str) -> str:
    """Escapes RTF control characters and encodes non-ASCII characters as
    `\\uN?` -- RTF's Unicode-escape-with-ANSI-fallback syntax (`N` a signed
    16-bit value, `?` the fallback byte a non-Unicode-aware reader shows
    instead). Every script this app supports (Devanagari, Bengali, Gurmukhi,
    Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam, Perso-Arabic) fits in
    the Basic Multilingual Plane, so this covers all of them; the >0x8000
    branch is the correct signed-16-bit encoding for the upper half of the
    BMP (unused by any currently-supported script, but not a source of
    incorrect output if one is added later).
    """
    parts: list[str] = []
    for ch in text:
        code = ord(ch)
        if ch == "\\":
            parts.append("\\\\")
        elif ch == "{":
            parts.append("\\{")
        elif ch == "}":
            parts.append("\\}")
        elif code > 127:
            signed = code if code < 0x8000 else code - 0x10000
            parts.append(f"\\u{signed}?")
        else:
            parts.append(ch)
    return "".join(parts)


def _escape(text: str) -> str:
    return html_lib.escape(text, quote=False)


# Maps this app's internal language names to BCP-47 tags for the rendered
# PDF's `<html lang="">` -- accessibility/metadata only, doesn't affect
# shaping (that's driven by the actual script of the text, which Pango/
# HarfBuzz detect from the Unicode codepoints themselves).
_HTML_LANG_CODES = {
    "hindi": "hi",
    "tamil": "ta",
    "telugu": "te",
    "kannada": "kn",
    "bengali": "bn",
    "malayalam": "ml",
    "marathi": "mr",
    "gujarati": "gu",
    "punjabi": "pa",
    "odia": "or",
    "urdu": "ur",
    "assamese": "as",
    "sanskrit": "sa",
    "konkani": "kok",
    "nepali": "ne",
    "maithili": "mai",
    "dogri": "doi",
    "bodo": "brx",
    "sindhi": "sd",
    "kashmiri": "ks",
    "santali": "sat",
    "manipuri": "mni",
}


def _html_lang(language: str) -> str:
    return _HTML_LANG_CODES.get(language, "en")
