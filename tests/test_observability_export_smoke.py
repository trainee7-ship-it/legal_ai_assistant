"""End-to-end: spans reach an OTLP receiver and errors reach Sentry, scrubbed."""

import subprocess
import sys
from pathlib import Path


def test_otel_and_sentry_export_without_leaking_content() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "observability_smoke.py"
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stdout[-800:] + result.stderr[-800:]
