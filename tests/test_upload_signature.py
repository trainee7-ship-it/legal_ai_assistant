"""Uploads must be what their extension says; rejected files are not retained."""

import asyncio
import io
from pathlib import Path

import pytest
from starlette.datastructures import UploadFile

from app.core.config import settings
from app.core.exceptions import BadRequestError
from app.services.document_service import DocumentService
from app.utils.upload_signature import content_matches_extension

PDF = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
ZIP = b"PK\x03\x04" + b"\x00" * 20
EXE = b"MZ\x90\x00" + b"\x00" * 60


def _check(tmp_path: Path, name: str, data: bytes) -> bool:
    path = tmp_path / name
    path.write_bytes(data)
    return content_matches_extension(path, path.suffix.lower())


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("a.pdf", PDF),
        ("a.pdf", b"junk" * 50 + PDF),  # header within the first KiB is legal
        ("a.docx", ZIP),
        ("a.odt", ZIP),
        ("a.png", PNG),
        ("a.jpg", b"\xff\xd8\xff\xe0" + b"x" * 10),
        ("a.txt", "सादा पाठ\nplain text".encode()),
        ("a.csv", b"a,b\n1,2\n"),
        ("a.json", b'{"k": 1}'),
        ("a.html", b"<html><body>hi</body></html>"),
        ("a.rtf", rb"{\rtf1\ansi hello}"),
    ],
)
def test_genuine_files_are_accepted(tmp_path: Path, name: str, data: bytes) -> None:
    assert _check(tmp_path, name, data)


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("report.pdf", EXE),
        ("report.pdf", b""),
        ("report.pdf", b"just text, no pdf header"),
        ("doc.docx", EXE),
        ("pic.png", PDF),
        ("pic.jpg", EXE),
        ("notes.txt", EXE),
        ("notes.txt", b"#!/bin/sh\nrm -rf /\n"),
        ("notes.txt", ZIP),
        ("notes.txt", b"abc\x00def"),
        ("data.csv", b"\x7fELF" + b"\x00" * 30),
        ("x.rtf", b"not rtf"),
    ],
)
def test_spoofed_files_are_rejected(tmp_path: Path, name: str, data: bytes) -> None:
    assert not _check(tmp_path, name, data)


class _CleanScanner:
    async def scan(self, _path: Path) -> None:
        return None


def test_upload_route_rejects_spoofed_content_and_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "upload_storage_dir", tmp_path)
    service = DocumentService.__new__(DocumentService)
    service.scanner = _CleanScanner()  # type: ignore[attr-defined]
    upload = UploadFile(io.BytesIO(EXE), filename="contract.pdf")
    with pytest.raises(BadRequestError, match="does not match"):
        asyncio.run(service.upload_and_index(upload))
    assert list(tmp_path.iterdir()) == []
