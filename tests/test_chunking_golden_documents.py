"""Golden checks on the real KB PDFs: every section the Act contains must come out of
the chunker as its own tagged chunk. These are the documents whose headings the
chunker once missed (plain-hyphen shape in the Hindu Marriage Act; title-less
"101. Upon complaint ..." shape in BNSS/BNS), so a regression in heading detection
fails here instead of silently making sections unanswerable.

Skipped when the PDF is not present (e.g. a checkout without `storage/`).
"""

import asyncio
from pathlib import Path

import pytest

from app.rag.chunker import SectionAwareChunker
from app.rag.loader import DocumentLoader
from app.rag.metadata import MetadataExtractor
from app.rag.pipeline import IndexingPipeline

KB = Path(__file__).resolve().parent.parent / "storage" / "knowledge_base"


async def _sections(filename: str) -> set[str]:
    pipeline = IndexingPipeline.__new__(IndexingPipeline)  # only _clean_document_text is needed
    document = await DocumentLoader().load(KB / filename)
    pipeline._clean_document_text(document)
    extractor = MetadataExtractor()
    found: set[str] = set()
    parent: dict[str, dict[str, str]] = {}
    for chunk in await SectionAwareChunker().chunk(document):
        for key in ("section_number", "article_number", "chapter", "section_number_provenance"):
            chunk.metadata.pop(key, None)
        chunk.metadata = await extractor.extract(chunk.text, chunk.metadata)
        parent_id = chunk.metadata.get("parent_section_id")
        if parent_id:
            if chunk.metadata.get("section_number_provenance") == "heading":
                parent[parent_id] = {
                    key: chunk.metadata[key]
                    for key in ("section_number", "section_number_provenance")
                    if key in chunk.metadata
                }
            elif parent_id in parent:
                chunk.metadata.update(parent[parent_id])
        if chunk.metadata.get("section_number"):
            found.add(str(chunk.metadata["section_number"]))
    return found


@pytest.mark.parametrize(
    ("filename", "expected_numbers"),
    [
        ("BNSS_2023_Official_Gazette.pdf", range(1, 532)),
        ("The_Bhara_Tiy_A_Ny_A_Y_A_Sanhita_2023_5.pdf", range(1, 359)),
        ("The_Bhara_Tiy_A_Sakshy_A_Adhiniy_Am_2023_6.pdf", range(1, 171)),
    ],
)
def test_criminal_codes_chunk_into_every_section(filename: str, expected_numbers: range) -> None:
    if not (KB / filename).exists():
        pytest.skip(f"{filename} not available")
    found = asyncio.run(_sections(filename))
    missing = [n for n in expected_numbers if str(n) not in found]
    assert not missing, f"{filename}: sections without a chunk of their own: {missing[:20]}"


def test_hindu_marriage_act_divorce_sections_are_their_own_chunks() -> None:
    filename = "Hindu_Marriage_Act_1955_India_Code.pdf"
    if not (KB / filename).exists():
        pytest.skip(f"{filename} not available")
    found = asyncio.run(_sections(filename))
    assert {"13", "13A", "13B", "14", "24", "25"} <= found
