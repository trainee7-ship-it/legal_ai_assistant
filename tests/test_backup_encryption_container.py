"""The encrypted bundle container: round-trip, and every tamper mode is caught."""

import importlib.util
import struct
from pathlib import Path

import pytest
from cryptography.fernet import Fernet

_SPEC = importlib.util.spec_from_file_location(
    "backup_encrypted", Path(__file__).resolve().parents[1] / "scripts" / "backup_encrypted.py"
)
assert _SPEC and _SPEC.loader
be = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(be)


@pytest.fixture
def payload(tmp_path: Path) -> Path:
    path = tmp_path / "plain.bin"
    path.write_bytes(bytes(range(256)) * 20_000)  # ~5 MB -> several chunks
    return path


def _chunks(blob: bytes) -> list[bytes]:
    out, pos = [], len(be.MAGIC)
    while pos < len(blob):
        (size,) = struct.unpack(">I", blob[pos : pos + 4])
        out.append(blob[pos : pos + 4 + size])
        pos += 4 + size
    return out


def test_round_trip_and_ciphertext_hides_content(tmp_path: Path, payload: Path) -> None:
    key = Fernet(Fernet.generate_key())
    sealed, opened = tmp_path / "b.enc", tmp_path / "out.bin"
    digest = be.encrypt_file(payload, sealed, key)
    assert be.decrypt_file(sealed, opened, key) == digest
    assert opened.read_bytes() == payload.read_bytes()
    assert payload.read_bytes()[:64] not in sealed.read_bytes()


def test_wrong_key_flipped_byte_and_truncation_are_rejected(tmp_path: Path, payload: Path) -> None:
    key = Fernet(Fernet.generate_key())
    sealed = tmp_path / "b.enc"
    be.encrypt_file(payload, sealed, key)
    blob = sealed.read_bytes()

    def attempt(data: bytes, fernet: Fernet = key) -> None:
        bad = tmp_path / "bad.enc"
        bad.write_bytes(data)
        be.decrypt_file(bad, tmp_path / "o", fernet)

    with pytest.raises(be.BackupError):
        attempt(blob, Fernet(Fernet.generate_key()))
    flipped = bytearray(blob)
    flipped[len(be.MAGIC) + 100] ^= 0x01
    with pytest.raises(be.BackupError):
        attempt(bytes(flipped))
    with pytest.raises(be.BackupError, match="truncated"):
        attempt(blob[:-10])
    with pytest.raises(be.BackupError, match="bad header"):
        attempt(b"NOTABACKUP" + blob)


def test_dropped_swapped_or_appended_chunks_are_rejected(tmp_path: Path, payload: Path) -> None:
    key = Fernet(Fernet.generate_key())
    sealed = tmp_path / "b.enc"
    be.encrypt_file(payload, sealed, key)
    parts = _chunks(sealed.read_bytes())
    assert len(parts) >= 3

    def attempt(chunks: list[bytes]) -> None:
        bad = tmp_path / "bad.enc"
        bad.write_bytes(be.MAGIC + b"".join(chunks))
        be.decrypt_file(bad, tmp_path / "o", key)

    with pytest.raises(be.BackupError):
        attempt(parts[:1] + parts[2:])  # dropped a middle chunk
    with pytest.raises(be.BackupError):
        attempt([parts[1], parts[0], *parts[2:]])  # reordered
    with pytest.raises(be.BackupError):
        attempt(parts[:-1])  # lost the final chunk
    with pytest.raises(be.BackupError):
        attempt([*parts, parts[0]])  # data after the final chunk


def test_missing_or_invalid_key_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BACKUP_ENCRYPTION_KEY", raising=False)
    with pytest.raises(be.BackupError, match="not set"):
        be._fernet()
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", "not-a-key")
    with pytest.raises(be.BackupError, match="valid Fernet key"):
        be._fernet()
