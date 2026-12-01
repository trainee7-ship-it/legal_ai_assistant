"""Content sniffing for uploads: the extension a client claims must match the bytes.

Extension checks alone let `malware.exe` through as `report.pdf`. This module
looks at the file's leading bytes:

* binary formats (PDF, DOCX/ODT zip containers, PNG/JPEG/TIFF/BMP) must start
  with their own signature;
* every other type (text-like) must not start with an executable/archive magic
  number and must not contain NUL bytes in its first block (a text file with
  binary content is not text).

It complements, and never replaces, the malware scan.
"""

from __future__ import annotations

from pathlib import Path

_PDF_WINDOW = 1024  # the PDF spec allows junk before `%PDF-` within the first 1 KiB
_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    ".docx": (b"PK\x03\x04",),
    ".odt": (b"PK\x03\x04",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".tiff": (b"II*\x00", b"MM\x00*"),
    ".tif": (b"II*\x00", b"MM\x00*"),
    ".bmp": (b"BM",),
}
_EXECUTABLE_MAGIC: tuple[bytes, ...] = (
    b"MZ",  # Windows PE
    b"\x7fELF",
    b"\xca\xfe\xba\xbe",  # Mach-O fat / Java class
    b"\xcf\xfa\xed\xfe",
    b"\xfe\xed\xfa\xce",
    b"#!",  # script with an interpreter line
    b"PK\x03\x04",  # zip-like container claiming to be plain text
    b"Rar!",
    b"7z\xbc\xaf",
    b"\x1f\x8b",  # gzip
)
_TEXT_LIKE = {".txt", ".md", ".markdown", ".html", ".htm", ".json", ".csv", ".rtf"}


def content_matches_extension(path: Path, suffix: str) -> bool:
    """True when the file's bytes are plausible for the (lower-cased) extension."""
    with path.open("rb") as handle:
        head = handle.read(4096)
    if not head:
        return False
    if suffix == ".pdf":
        return b"%PDF-" in head[:_PDF_WINDOW]
    if suffix in _SIGNATURES:
        return any(head.startswith(sig) for sig in _SIGNATURES[suffix])
    if suffix in _TEXT_LIKE:
        if suffix == ".rtf":
            return head.lstrip().startswith(b"{\\rtf")
        return not head.startswith(_EXECUTABLE_MAGIC) and b"\x00" not in head
    return True
