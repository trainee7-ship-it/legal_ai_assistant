import pytest

from app.drafting.export import PdfDraftExporter
from app.drafting.workflow_localization import SUPPORTED_WORKFLOW_LANGUAGES, workflow_labels


@pytest.mark.parametrize("language", sorted(SUPPORTED_WORKFLOW_LANGUAGES))
def test_readable_pdf_roundtrip_for_every_supported_workflow_language(tmp_path, language):
    import pymupdf

    labels = workflow_labels(language)
    path = tmp_path / f"{language}.pdf"
    PdfDraftExporter().export(
        labels["review"],
        {
            "Facts of the Case": "1. " + labels["role"] + "\n\n2. " + labels["outcome"],
            "Prayer": "a) " + labels["review"],
        },
        path,
        language,
    )
    document = pymupdf.open(path)
    assert len(document) > 0
    text = " ".join(page.get_text() for page in document)
    assert text.strip()
    assert "\ufffd" not in text
    # At least the Native title/body glyphs must survive text extraction.
    assert any(character in text for character in labels["role"] if character.isalpha())
