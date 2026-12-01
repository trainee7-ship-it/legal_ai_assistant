import asyncio

from app.rag.chunker import SectionAwareChunker
from app.rag.types import LoadedDocument


def test_section_aware_chunker_preserves_document_metadata() -> None:
    document = LoadedDocument(
        document_id="doc-1",
        filename="act.txt",
        text="Section 1 Short title\nText\n\nSection 2 Definitions\nMore text",
        metadata={"source_document": "act.txt"},
    )
    chunks = asyncio.run(SectionAwareChunker(max_chars=120, overlap_chars=10).chunk(document))
    assert chunks
    assert chunks[0].metadata["source_document"] == "act.txt"
    assert chunks[0].document_id == "doc-1"


def test_large_section_chunks_keep_parent_and_part_identity() -> None:
    clauses = [
        f"Clause {index} gives a distinct legal requirement with supporting context."
        for index in range(30)
    ]
    document = LoadedDocument(
        document_id="long-act",
        filename="long-act.txt",
        text="Section 12 Duties\n" + " ".join(clauses),
        metadata={"source_document": "long-act.txt"},
    )

    chunks = asyncio.run(SectionAwareChunker(max_chars=260, overlap_chars=40).chunk(document))

    assert len(chunks) > 2
    assert len({chunk.metadata["parent_section_id"] for chunk in chunks}) == 1
    assert [chunk.metadata["section_part_index"] for chunk in chunks] == list(
        range(1, len(chunks) + 1)
    )
    assert all(chunk.metadata["section_part_count"] == len(chunks) for chunk in chunks)
    assert all(chunk.metadata["section_heading"] == "Section 12 Duties" for chunk in chunks)
    combined = " ".join(chunk.text for chunk in chunks)
    assert all(clause in combined for clause in clauses)


def test_section_with_no_title_still_forms_its_own_boundary() -> None:
    # Real text: BNSS_2023_Official_Gazette.pdf prints section 173 (FIR
    # registration) with no title/dash at all -- straight from "173." into
    # "(1)". Confirmed live: without this boundary shape, sections 172/173/174
    # (and 181, 223, 397, ...) across the whole document got packed into
    # shared buffers, and the packed buffer's OWN section_number ended up
    # "64" -- a bare cross-reference mentioned mid-sentence, not any of the
    # sections actually present -- because nothing split them apart to begin
    # with.
    text = (
        "172. Some earlier section text continues here about arrest procedure and related matters "
        "that go on for a while so this paragraph is not trivially short.\n"
        "173. (1) Every information relating to the commission of a cognizable offence, irrespective "
        "of the area where the offence is committed, may be given orally or by electronic communication "
        "to an officer in charge of a police station, and if given orally, it shall be reduced to writing."
    )
    document = LoadedDocument(
        document_id="bnss-doc",
        filename="BNSS_2023_Official_Gazette.pdf",
        text=text,
        metadata={"source_document": "BNSS_2023_Official_Gazette.pdf"},
    )

    chunks = asyncio.run(SectionAwareChunker(max_chars=2400, overlap_chars=250).chunk(document))

    assert len(chunks) == 2
    assert chunks[0].text.startswith("172.")
    assert chunks[1].text.startswith("173. (1)")


def test_period_terminated_title_on_its_own_line_still_forms_its_own_boundary() -> None:
    # Real text (IT_Act_2000_India_Code.pdf, Chapter XI, ss.65/66/67).
    # This Gazette-style bare Act prints a title that ends in an ordinary
    # period, with the operative body starting fresh on the NEXT line -- no
    # em/en-dash, no "(1)" and no grammatical-opener word immediately after
    # the number, so none of the four existing boundary shapes matched.
    # Confirmed live: ss.65/66/67 (and 50+ others in the same document) were
    # all silently packed into one shared buffer; only the FIRST heading
    # scanned in that buffer kept a `section_number` at all, so an exact
    # "IT Act Section 67" citation query could never resolve to its own text.
    text = (
        "65.   Tampering with computer  source documents.\n"
        "Whoever knowingly or intentionally conceals, destroys or alters any computer source code "
        "required to be kept or maintained by law shall be punishable with imprisonment up to three "
        "years, or with fine which may extend up to two lakh rupees, or with both.\n"
        "66.  Hacking with computer system.\n"
        " (1) Whoever with the intent to cause wrongful loss or damage commits hack.\n"
        "67.  Publishing of information which is obscene in electronic form.\n"
        "Whoever publishes or transmits any material which is lascivious shall be punished."
    )
    document = LoadedDocument(
        document_id="it-act-doc",
        filename="IT_Act_2000_India_Code.pdf",
        text=text,
        metadata={"source_document": "IT_Act_2000_India_Code.pdf"},
    )

    chunks = asyncio.run(SectionAwareChunker(max_chars=2400, overlap_chars=250).chunk(document))

    assert len(chunks) == 3
    assert chunks[0].text.startswith("65.")
    assert chunks[1].text.startswith("66.")
    assert chunks[2].text.startswith("67.")


def test_period_terminated_title_does_not_split_on_a_wrapped_footnote_number() -> None:
    # Real text (EVIDENCE_ACT_1872_Official.pdf's own footnote block).
    # Confirmed live: a numbered footnote LIST whose number and text wrap
    # onto separate physical lines ("2. \nIns. ibid.") must NOT be mistaken
    # for this same period-terminated-title heading shape -- both the number
    # and the title text must be on the SAME line for a genuine heading.
    text = (
        "the seals of Courts of Admiralty and Maritime Jurisdiction and of Notaries Public.\n"
        "1. \n"
        "Subs. by the A. O. 1950 for the former para.\n"
        "2. \n"
        "Ins. ibid.\n"
        "3. \n"
        'Subs., ibid., for "Her Majesty\'s".'
    )
    document = LoadedDocument(
        document_id="evidence-act-doc",
        filename="EVIDENCE_ACT_1872_Official.pdf",
        text=text,
        metadata={"source_document": "EVIDENCE_ACT_1872_Official.pdf"},
    )

    chunks = asyncio.run(SectionAwareChunker(max_chars=2400, overlap_chars=250).chunk(document))

    # No heading-shaped boundary anywhere -- falls back to plain paragraph
    # packing, exactly as before this pattern existed.
    assert len(chunks) == 1


def test_ascii_hyphen_section_headings_split_into_their_own_chunks() -> None:
    text = (
        "Contents\n13 Divorce\n\n"
        "12. Voidable Marriages.-(1) Any marriage may be annulled.\n"
        "(2) Nothing herein.\n"
        "13. Divorce - (1) Any marriage may be dissolved by a decree of divorce on the ground of\n"
        "cruelty.\n"
        "13-A. Alternate Relief in Divorce Proceedings. - If any proceeding is brought.\n"
        "14. No petition for divorce to be presented within one year of marriage.- \n"
        "(1) Notwithstanding anything in this Act.\n"
    )
    document = LoadedDocument(
        document_id="hma", filename="hma.pdf", text=text, metadata={"source_document": "hma.pdf"}
    )
    chunks = asyncio.run(SectionAwareChunker().chunk(document))
    starts = [chunk.text.split(" ", 1)[0] for chunk in chunks if chunk.text[0].isdigit()]
    assert starts == ["12.", "13.", "13-A.", "14."]


def test_numbering_sequence_recovers_headings_the_opener_word_list_misses() -> None:
    # "101. Upon complaint ..." has no title, dash or "(1)" and "Upon" is not on the
    # closed opener list, so only "previous heading + 1" can tell it is section 101.
    text = (
        "100. Any Magistrate may issue a search-warrant for the place named.\n"
        "101. Upon complaint made on oath of the abduction of a woman, a Magistrate may\n"
        "order immediate search.\n"
        "102. Whoever resists the search shall be punished.\n"
        "5. Subs. by Act 3 of 2020, s. 2 for the words.\n"
        "103. Every search shall be made in presence of two witnesses.\n"
    )
    document = LoadedDocument(
        document_id="seq", filename="seq.pdf", text=text, metadata={"source_document": "seq.pdf"}
    )
    chunks = asyncio.run(SectionAwareChunker().chunk(document))
    assert [c.text.split(".", 1)[0] for c in chunks] == ["100", "101", "102", "103"]
    # only 101 needed the hint; "Whoever"/"Every" are already recognised openers
    assert [c.metadata.get("section_heading_hint") for c in chunks] == [None, "101", None, None]
    # a footnote number that is not "previous + 1" is never a split point
    assert "5. Subs. by Act 3 of 2020" in chunks[2].text
