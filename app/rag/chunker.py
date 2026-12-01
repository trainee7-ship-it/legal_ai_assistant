import hashlib
import re
from uuid import uuid4

from app.rag.metadata import SECTION_HEADING_ASCII_HYPHEN_BODY
from app.rag.types import DocumentChunk, LoadedDocument


class _PageMap:
    """Maps a character offset in the joined document text back to its page.

    The chunker splits `document.text`, which the loader built by joining the
    per-page texts. Rather than re-splitting text (which would fight the
    section-aware boundaries this chunker exists to respect), each page's
    character span in that joined string is recorded once, and a chunk's page
    is then the span its text actually lands in.

    Built from the SAME separator the loader used, so the offsets are exact
    rather than estimated. If a document is not paginated the map is empty and
    every lookup returns `None` -- a TXT file has no page 1, and saying it does
    would be an invented citation.
    """

    def __init__(self, document: LoadedDocument) -> None:
        self._spans: list[tuple[int, int, int, str]] = []
        # OCR quality ESTIMATE per page (see `ocr_quality`); empty for a text layer.
        self._quality: dict[int, str] = {
            page.page_number: page.ocr_quality for page in document.pages if page.ocr_quality
        }
        if not document.pages:
            return
        # The loader joins embedded-text pages with "\n" and OCR pages with
        # "\n\n"; derive which from the document itself rather than guessing.
        separator = "\n\n" if document.metadata.get("ocr_applied") else "\n"
        # The offsets are only meaningful if the pages actually reconstruct the
        # text being chunked. A `LoadedDocument` assembled elsewhere -- or one
        # whose text was post-processed after loading -- would otherwise yield
        # spans pointing at the wrong places, and every page number derived from
        # them would be confidently wrong. Verify, and decline to attribute any
        # page at all when it does not hold.
        if separator.join(page.text for page in document.pages) != document.text:
            return
        cursor = 0
        for page in document.pages:
            start = cursor
            end = start + len(page.text)
            self._spans.append((start, end, page.page_number, page.extraction_method))
            cursor = end + len(separator)

    def page_starts(self, offset: int, length: int) -> list[list[int]]:
        """`[[page, offset_within_chunk], ...]` for every page a chunk at
        `offset` (length `length`) touches, so a quote inside a multi-page chunk
        can later be assigned the page it is really on."""
        end = offset + length
        return [
            [page, max(0, start - offset)]
            for start, stop, page, _method in self._spans
            if start < end and stop > offset
        ]

    def worst_quality(self, first: int | None, last: int | None) -> str | None:
        """The weakest OCR quality estimate among pages `first..last`, or `None`
        when none of them went through OCR."""
        if first is None or not self._quality:
            return None
        from app.rag.ocr_quality import worst_quality

        end = last if last is not None else first
        return worst_quality([self._quality.get(page) for page in range(first, end + 1)])

    def locate(
        self, text: str, search_from: int, haystack: str
    ) -> tuple[int | None, int | None, str | None, int]:
        """`(first_page, last_page, extraction_method, next_search_offset)`.

        `search_from` makes the scan forward-only: chunks are emitted in
        document order, so a later chunk can never match an earlier page's copy
        of a repeated heading.
        """
        if not self._spans:
            return None, None, None, search_from
        probe = text[:200].strip()
        offset = haystack.find(probe, search_from) if probe else -1
        if offset < 0:
            offset = haystack.find(probe) if probe else -1
        if offset < 0:
            # The chunk text was transformed (overlap carry, large-split) and no
            # longer appears verbatim. No page can be attributed with
            # confidence, so none is claimed.
            return None, None, None, search_from
        end = offset + len(text)
        touched = [span for span in self._spans if span[0] < end and span[1] > offset]
        if not touched:
            return None, None, None, offset
        methods = {span[3] for span in touched if span[3] != "none"}
        method = methods.pop() if len(methods) == 1 else ("mixed" if methods else None)
        return touched[0][2], touched[-1][2], method, offset


class SectionAwareChunker:
    def __init__(self, max_chars: int = 2400, overlap_chars: int = 250) -> None:
        self._sequence_hints: dict[str, str] = {}
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    async def chunk(self, document: LoadedDocument) -> list[DocumentChunk]:
        self._page_map = _PageMap(document)
        self._page_map_document_id = document.document_id
        self._search_offset = 0
        sections, has_clean_headings = self._split_on_legal_boundaries(document.text)
        if has_clean_headings:
            # Every section already has its own real heading boundary -- keep each
            # one as its own chunk instead of packing several into one buffer.
            # Packing was silently discarding section_number metadata for every
            # section but the first in a shared buffer (confirmed: 131/303 BNS
            # sections, 43%, lost their tag this way -- MetadataExtractor._section_number()
            # only ever records the FIRST heading match per chunk, so a merged
            # buffer can represent at most one section).
            clean_chunks: list[DocumentChunk] = []
            for section in sections:
                if len(section) <= self.max_chars:
                    clean_chunks.append(
                        self._make_chunk(document, section, self._hint_metadata(section))
                    )
                else:
                    parts = self._split_large(section)
                    parent_id = self._parent_section_id(document, section)
                    heading = section.splitlines()[0].strip()[:300]
                    for index, part in enumerate(parts):
                        clean_chunks.append(
                            self._make_chunk(
                                document,
                                part,
                                {
                                    "parent_section_id": parent_id,
                                    "section_part_index": index + 1,
                                    "section_part_count": len(parts),
                                    "section_heading": heading,
                                    **((self._hint_metadata(section) or {}) if index == 0 else {}),
                                },
                            )
                        )
            return clean_chunks
        chunks: list[DocumentChunk] = []
        buffer = ""
        for section in sections:
            candidate = f"{buffer}\n\n{section}".strip()
            if len(candidate) <= self.max_chars:
                buffer = candidate
                continue
            if buffer:
                chunks.append(self._make_chunk(document, buffer))
                # The tail-overlap + this section might ITSELF still exceed max_chars
                # (e.g. a table with no blank-line breaks, like BNSS's First Schedule
                # offence-classification table, comes back as one multi-hundred-KB
                # "section" from _split_on_legal_boundaries's paragraph-split fallback).
                # Route it through _split_large instead of assuming a single flush at
                # the end of the loop will catch an oversized buffer -- previously it
                # didn't: an oversized buffer left dangling here only got caught by the
                # unconditional `if buffer: chunks.append(...)` after the loop, which
                # emitted it whole with no size check at all.
                carried = f"{buffer[-self.overlap_chars :]}\n\n{section}".strip()
                if len(carried) <= self.max_chars:
                    buffer = carried
                else:
                    for part in self._split_large(carried):
                        chunks.append(self._make_chunk(document, part))
                    buffer = ""
            else:
                for part in self._split_large(section):
                    chunks.append(self._make_chunk(document, part))
                buffer = ""
        if buffer:
            chunks.append(self._make_chunk(document, buffer))
        return chunks

    def _split_on_legal_boundaries(self, text: str) -> tuple[list[str], bool]:
        # Prefixed headings ("Section 173", "Article 21") cover most sources, but acts
        # like BNS/BNSS/BSA number their own sections bare ("318. Cheating.—...", no
        # "Section" prefix) -- the em/en-dash requirement (mirroring SECTION_HEADING_RE)
        # keeps this from also splitting on TOC entries and footnote/cross-reference
        # numbers, which don't have the dash-separated operative body.
        # A third shape (mirroring SECTION_HEADING_NO_TITLE_RE in metadata.py):
        # some official sources open a section straight on subsection (1) with no
        # title/dash at all ("173. (1) Every information..." -- confirmed live in
        # BNSS_2023_Official_Gazette.pdf). Without this branch the whole document
        # never split on a section boundary at all, so unrelated sections were
        # packed into one buffer and every section after the first silently lost
        # its own identity.
        # A fourth shape (mirroring SECTION_HEADING_GRAMMATICAL_OPENER_RE in
        # metadata.py -- see its own comment for the full BNS Sections 20-27/
        # 29-36/38-42 live repro): no title, no dash, no "(1)" either, straight
        # into a grammatically complete operative sentence ("20.Nothing is an
        # offence...", "29.The exceptions in sections 25, 26 and 27..."). Same
        # closed, hand-checked vocabulary as that pattern, kept in sync with it.
        # BSA review pass (Task 2, 2026-09-29): extended with BSA's own
        # confirmed real openers -- see `app.rag.metadata.
        # SECTION_HEADING_GRAMMATICAL_OPENER_RE`'s comment for the full list
        # and its live-confirmed source. Kept byte-for-byte in sync with that
        # pattern's alternation (both here and in `starts_with_heading` below).
        _GRAMMATICAL_OPENERS = (
            r"Nothing|Whoever|Every|When|Where|If|"
            r"No\s+person|Any\s+person|A\s+person|A\s+consent|The\s+right|Subject\s+to|"
            r"In\s+cases|The\s+exceptions|No\s+communication|Except|"
            r"A\s+confession|A\s+witness|Admissions\s+are|All\s+facts|All\s+persons|"
            r"An\s+accomplice|An\s+admission|An\s+attested|An\s+entry|Any\s+party|"
            r"Any\s+witness|Any\s+writing|Documents\s+shall|Entries\s+in|"
            r"Evidence\s+given|Evidence\s+may|Facts\s+necessary|Facts,?\s+not|"
            r"Facts\s+showing|Facts\s+which|In\s+a\s+prosecution|In\s+civil\s+cases|"
            r"In\s+criminal\s+proceedings|In\s+order\s+to|In\s+suits|"
            r"Judgments,?\s+orders|Judgments\s+or\s+orders|No\s+Judge|No\s+Magistrate|"
            r"No\s+acceptor|No\s+fact|No\s+one\s+shall|No\s+particular|No\s+public|"
            r"No\s+such|No\s+tenant|No\s+witness|Oral\s+admissions|Oral\s+evidence|Persons\s+who|"
            r"Primary\s+evidence|Secondary\s+evidence|Statements\s+made|"
            r"Statements\s+of|Statements,?\s+written|Such\s+certified|"
            r"The\s+Court\s+(?:shall|may)|The\s+Judge|The\s+admission|The\s+burden|"
            r"The\s+contents|The\s+credit|The\s+existence|The\s+fact\s+that|"
            r"The\s+improper|The\s+order|Whenever\s+any|Whenever\s+the|"
            r"Witnesses\s+to"
        )
        pattern = (
            r"(?=\n\s*(?:Section|Sec\.|Article|Rule|Chapter)\s+[0-9A-ZIVXLC])"
            # `\s*` (zero-or-more), not `\s+` -- BSA review pass (2026-09-29):
            # this previously required at least one space between the number's
            # period and the title's first letter, but `\s*` is what
            # `SECTION_HEADING_RE` in metadata.py has always used for the
            # identical shape (both are meant to "recognise the same shapes",
            # per this method's own module-level docstring). Confirmed live:
            # every title+dash BSA section in `The_Bhara_Tiy_A_Sakshy_A_
            # Adhiniy_Am_2023_6.pdf` has NO space after the period
            # ("77.The following public documents may be proved as
            # follows:--"), so this alternative never fired for this
            # document's own title+dash sections at all -- they silently
            # merged into whichever section preceded them, and that merged
            # buffer's `section_number` (an unrelated `heading`-tier match
            # elsewhere in the buffer, since HEADING_RE is checked before any
            # other tier) then overrode the correctly-recognised but
            # lower-priority section actually at the buffer's own start.
            r"|(?=\n[ \t]*(?:\d{1,2}\*?\[)?\d{1,4}(?:-?[A-Z]{1,2})?\.\s*[A-Z][^\n]{0,140}?[—–])"
            r"|(?=\n[ \t]*(?:\d{1,2}\*?\[)?\d{1,4}(?:-?[A-Z]{1,2})?\.\s*\(1\))"
            rf"|(?=\n[ \t]*(?:\d{{1,2}}\*?\[)?\d{{1,4}}(?:-?[A-Z]{{1,2}})?\.\s*(?:{_GRAMMATICAL_OPENERS})\b)"
            # A FIFTH shape (Part 29, 2026-09-29, mirrors `SECTION_HEADING_
            # PERIOD_TITLE_RE` in `app/rag/metadata.py` -- see that pattern's
            # own comment for the live-confirmed source and the corpus-wide
            # false-positive check): a title that ends in an ordinary period
            # with the operative body starting on the NEXT line, no em/en-dash
            # anywhere ("43.  Penalty for damage to computer, computer system,
            # etc.\nIf any person..."). Requires literal same-line spacing
            # (`[ \t]{2,}`, not `\s`) between the number and the title, and the
            # title's own closing period to be the last thing on its line
            # (`[ \t]*\n`) -- both are what excluded footnote lists whose
            # number and text wrap onto separate physical lines.
            r"|(?=\n[ \t]*(?:\d{1,2}\*?\[)?\d{1,4}(?:-?[A-Z]{1,2})?\.[ \t]{2,}[A-Z][^\n\d]{0,140}?\.[ \t]*\n)"
            # A SIXTH shape (2026-10-12, mirrors `SECTION_HEADING_ASCII_
            # HYPHEN_RE` in `app/rag/metadata.py`): "13. Divorce - (1) Any
            # marriage..." with a plain ASCII hyphen (Hindu Marriage Act).
            r"|(?=\n[ \t]*(?:\d{1,2}\*?\[)?\d{1,4}(?:-?[A-Z]{1,2})?\.[ \t]*[A-Z]"
            + SECTION_HEADING_ASCII_HYPHEN_BODY
            + ")"
        )
        parts = [part.strip() for part in re.split(pattern, text) if part.strip()]
        starts_with_heading = bool(
            re.match(
                r"\s*(?:(?:Section|Sec\.|Article|Rule|Chapter)\s+[0-9A-ZIVXLC]|\d{1,4}[A-Z]{0,2}\.\s*[A-Z]|\d{1,4}[A-Z]{0,2}\.\s*\(1\)"
                rf"|\d{{1,4}}[A-Z]{{0,2}}\.\s*(?:{_GRAMMATICAL_OPENERS})\b"
                r"|\d{1,4}[A-Z]{0,2}\.[ \t]{2,}[A-Z][^\n\d]{0,140}?\.[ \t]*\n"
                r"|\d{1,4}(?:-?[A-Z]{1,2})?\.[ \t]*[A-Z]" + SECTION_HEADING_ASCII_HYPHEN_BODY + ")",
                text,
            )
        )
        if len(parts) <= 1 and not starts_with_heading:
            # No clean numbered-heading boundaries found -- fall back to paragraph
            # splitting and let chunk() pack multiple paragraphs per chunk as before
            # (unchanged behavior for FAQs, judgments, commentary, etc.).
            self._sequence_hints = {}
            return [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()], False
        parts, self._sequence_hints = self._split_on_numbering_sequence(parts)
        return parts, True

    # A bare "N. Capitalised words" line. On its own that shape is ambiguous
    # (footnotes, list items), so it is only ever treated as a heading when N is
    # exactly the previous heading's number + 1 -- see `_split_on_numbering_sequence`.
    _SEQUENCE_LINE_RE = re.compile(
        r"(?m)^[ \t]*(\d{1,4})\.[ \t]*(?=[A-Z\"“(\[])"
        r"(?!(?:Ins|Subs|Rep|Omitted|Added|Substituted|Inserted|Renumbered|Words)\b)"
    )
    _LEADING_NUMBER_RE = re.compile(r"\s*(?:\d{1,2}\*?\[)?(\d{1,4})[A-Z]{0,2}\.")

    def _split_on_numbering_sequence(self, parts: list[str]) -> tuple[list[str], dict[str, str]]:
        """Close the gap the closed opener-word list in `_split_on_legal_boundaries`
        cannot: an Act whose sections open straight into prose with NO title, dash
        or "(1)" ("101. Upon complaint made on oath of the abduction...", "108. Any
        Magistrate may direct...") has those headings missed whenever the first word
        is not on that list, so the section silently merged into the previous one
        (confirmed live: ~86 of BNSS's 531 sections and 16 of BNS's 358).

        Numbering is the reliable signal: once a section N is known, a line that
        starts "N+1." is that Act's next section, not a footnote or list item. The
        new part's number is returned as a hint so the metadata extractor tags it
        from its own heading instead of a cross-reference."""
        result: list[str] = []
        hints: dict[str, str] = {}
        for part in parts:
            leading = self._LEADING_NUMBER_RE.match(part)
            if not leading:
                result.append(part)
                continue
            last = int(leading.group(1))
            remaining = part
            remaining_hint: str | None = None  # the piece's own heading is already recognised
            while True:
                # A match at offset 0 would be the part's own heading, never a split point.
                split_at = next(
                    (
                        m
                        for m in self._SEQUENCE_LINE_RE.finditer(remaining)
                        if m.start() > 0 and int(m.group(1)) == last + 1
                    ),
                    None,
                )
                if split_at is None:
                    break
                head, tail = (
                    remaining[: split_at.start()].strip(),
                    remaining[split_at.start() :].strip(),
                )
                if not head or not tail:
                    break
                result.append(head)
                if remaining_hint:
                    hints[head[:300]] = remaining_hint
                last += 1
                remaining, remaining_hint = tail, str(last)
            result.append(remaining)
            if remaining_hint:
                hints[remaining[:300]] = remaining_hint
        return result, hints

    def _hint_metadata(self, section: str) -> dict[str, object] | None:
        hint = getattr(self, "_sequence_hints", {}).get(section[:300])
        return {"section_heading_hint": hint} if hint else None

    def _split_large(self, text: str) -> list[str]:
        """Split at paragraph/sentence/word boundaries where possible.

        The overlap remains verbatim so page attribution can still locate each
        part in the original document. Hard character cuts are a final fallback
        for tables or OCR runs with no usable boundary.
        """
        if len(text) <= self.max_chars:
            return [text]
        parts: list[str] = []
        start = 0
        minimum = max(self.max_chars // 2, self.overlap_chars + 1)
        while start < len(text):
            hard_end = min(start + self.max_chars, len(text))
            end = hard_end
            if hard_end < len(text):
                window = text[start + minimum : hard_end]
                candidates = [
                    window.rfind("\n\n"),
                    window.rfind(". "),
                    window.rfind("; "),
                    window.rfind(" "),
                ]
                boundary = next((candidate for candidate in candidates if candidate >= 0), -1)
                if boundary >= 0:
                    end = (
                        start
                        + minimum
                        + boundary
                        + (2 if window[boundary : boundary + 2] in {". ", "; "} else 0)
                    )
            part = text[start:end].strip()
            if part:
                parts.append(part)
            if end >= len(text):
                break
            start = max(end - self.overlap_chars, start + 1)
        return parts

    @staticmethod
    def _parent_section_id(document: LoadedDocument, section: str) -> str:
        digest = hashlib.sha256(f"{document.document_id}\0{section[:500]}".encode()).hexdigest()[
            :24
        ]
        return f"section:{digest}"

    def _make_chunk(
        self,
        document: LoadedDocument,
        text: str,
        extra_metadata: dict[str, object] | None = None,
    ) -> DocumentChunk:
        metadata = dict(document.metadata)
        if extra_metadata:
            metadata.update(extra_metadata)
        page_map = self._page_map_for(document)
        first, last, method, offset = page_map.locate(text, self._search_offset, document.text)
        self._search_offset = offset
        # Only ever set when a page was actually determined. Absent keys read as
        # "this source has no page evidence", which is the honest answer for a
        # TXT/DOCX/HTML source and for a chunk whose text could not be located
        # verbatim in the joined document.
        if first is not None:
            metadata["page_number"] = first
            metadata["page_start"] = first
            metadata["page_end"] = last
            if last is not None and last != first:
                metadata["page_range"] = f"{first}-{last}"
                # Only multi-page chunks need this; a single-page chunk's page
                # is already exact. Capped so a huge chunk cannot bloat metadata.
                metadata["page_offsets"] = page_map.page_starts(offset, len(text))[:40]
            if method:
                metadata["extraction_method"] = method
            # Recorded only when the chunk's pages were read by OCR AND the
            # estimate is weak, so a clean text-layer chunk carries no flag.
            quality = page_map.worst_quality(first, last)
            if quality in {"low", "unreadable"}:
                metadata["ocr_quality"] = "low"
        return DocumentChunk(
            chunk_id=str(uuid4()),
            document_id=document.document_id,
            text=text,
            metadata=metadata,
        )

    def _page_map_for(self, document: LoadedDocument) -> _PageMap:
        # Rebuilt whenever a different document arrives. `chunk()` is the only
        # public entry point and processes one document at a time, so a cache
        # keyed on document_id is enough and keeps the map off the constructor
        # (this chunker is shared as a long-lived instance by the pipeline).
        if getattr(self, "_page_map_document_id", None) != document.document_id:
            self._page_map = _PageMap(document)
            self._page_map_document_id = document.document_id
            self._search_offset = 0
        return self._page_map
