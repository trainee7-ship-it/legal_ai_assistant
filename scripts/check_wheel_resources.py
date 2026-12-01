"""Fail a release if required non-Python runtime files are missing from its wheel."""

import sys
from zipfile import ZipFile


def check(path: str) -> None:
    with ZipFile(path) as wheel:
        names = wheel.namelist()
        required = (
            "app/drafting/templates/bail_application.yaml",
            "app/llm/prompts/system_prompt.md",
            "app/llm/prompts/rag_prompt.md",
        )
        missing = [name for name in required if name not in names]
        for asset in ("index.html", "app.js", "styles.css", "drafting-locales.json", "workspace.bundle.js"):
            if not any(
                name.endswith(f"/share/legal-ai-assistant/frontend/{asset}") for name in names
            ):
                missing.append(asset)
        if missing:
            raise SystemExit(f"Wheel missing required runtime resources: {missing}")
        print("Wheel runtime resources verified.")


if __name__ == "__main__":
    check(sys.argv[1])
