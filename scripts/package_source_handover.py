"""Create a source-only handover snapshot with per-file and archive checksums."""

from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = {
    "app",
    "assets",
    "config",
    "database",
    "docker",
    "docs",
    "frontend",
    "scripts",
    "streamlit_app",
    "tests",
    "e2e",
    "benchmarks",
    ".github",
}
SOURCE_FILES = {
    ".env.example",
    ".gitignore",
    ".dockerignore",
    ".gitleaks.toml",
    "pyproject.toml",
    "uv.lock",
    "requirements.txt",
    "conftest.py",
    "Dockerfile",
    "README.md",
    "WINDOWS_SETUP.md",
    "ARCHITECTURE_REPORT.md",
    "docker-compose.yml",
    "docker-compose.production.yml",
    "docker-compose.phase1-test.yml",
    "docker-compose.phase2-test.yml",
}
SOURCE_EXTENSIONS = {
    ".py",
    ".ps1",
    ".sh",
    ".js",
    ".cjs",
    ".mjs",
    ".html",
    ".css",
    ".json",
    ".yaml",
    ".yml",
    ".sql",
    ".md",
    ".toml",
    ".txt",
    ".svg",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".ico",
    ".ttf",
    ".otf",
    ".woff2",
}
EXCLUDED_PARTS = {
    "__pycache__",
    "node_modules",
    "test_results",
    "storage",
    "output",
    "tmp",
    ".tmp",
    "models",
    ".venv",
    "logs",
}


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def include(path: Path) -> bool:
    if any(part in EXCLUDED_PARTS for part in path.parts):
        return False
    if any(part.startswith("evidence_") for part in path.parts):
        return False
    if path.name.startswith(".env"):
        return path.as_posix() == ".env.example"
    return path.as_posix() in SOURCE_FILES or (
        path.parts[0] in SOURCE_DIRS and path.suffix.lower() in SOURCE_EXTENSIONS
    )


def main() -> None:
    candidates = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")
    files = sorted({name for name in candidates if name and include(Path(name))})
    stamp = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y%m%d-%H%M%S")
    destination = ROOT / "output" / "handover"
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / f"legal-ai-source-{stamp}.zip"
    manifest = {
        "created_at": datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
        "git_base_revision": git("rev-parse", "HEAD"),
        "worktree_has_changes": bool(git("status", "--porcelain")),
        "scope": "Source snapshot; no personal .env, user data, KB data or model weights",
        "files": {},
    }
    hashes: dict[str, str] = {}
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in files:
            path = ROOT / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Source path must be an existing regular file: {name}")
            data = path.read_bytes()
            hashes[name] = hashlib.sha256(data).hexdigest()
            bundle.writestr(f"legal_ai_assistant/{name}", data)
        manifest["files"] = hashes
        bundle.writestr(
            "legal_ai_assistant/HANDOVER_MANIFEST.json",
            json.dumps(manifest, indent=2) + "\n",
        )
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{checksum}  {archive.name}\n", encoding="utf-8")
    print(f"Created {archive.name}: {len(files)} source files")


if __name__ == "__main__":
    main()
