"""Keep shaped Indic visuals as vector paths and add an exact logical text layer.

A shaped glyph can represent several different Unicode clusters. Reusing its
glyph ID as a PDF character code cannot express those clusters losslessly.
The visible outline layer and logical (invisible) text layer therefore have
separate encodings. No page is rasterized. Signing happens after this step.
"""

from io import BytesIO
from pathlib import Path
from typing import Any

import pymupdf
from fontTools import subset
from fontTools.ttLib import TTFont

# PyMuPDF native constructors have incomplete annotations; keep that boundary dynamic.
_pdf: Any = pymupdf


def write_searchable_indic_pdf(rendered: Any, output_path: Path) -> None:
    original = _pdf.open(stream=rendered.write_pdf(full_fonts=True), filetype="pdf")
    boxes = [
        [box for box in page._page_box.descendants() if getattr(box, "text", "").strip()]
        for page in rendered.pages
    ]
    logical = "\n".join(box.text.replace("\u00a0", " ") for page in boxes for box in page)
    fonts = []
    for source in rendered.fonts.values():
        # Retain only the actual logical codepoints. This also removes
        # space/NBSP aliases and unrelated non-BMP cmap entries from the
        # hidden font's PDF encoding.
        font = TTFont(BytesIO(source.file_content), fontNumber=source.index)
        options = subset.Options()
        options.layout_features = []
        options.recalc_timestamp = False
        sub = subset.Subsetter(options=options)
        sub.populate(text=logical)
        sub.subset(font)
        buffer = BytesIO()
        font.save(buffer)
        fonts.append(_pdf.Font(fontbuffer=buffer.getvalue()))
        font.close()
    target = _pdf.open()
    try:
        for index, original_page in enumerate(original):
            svg = original_page.get_svg_image(text_as_path=True).encode()
            with (
                _pdf.open(stream=svg, filetype="svg") as vector_source,
                _pdf.open(stream=vector_source.convert_to_pdf(), filetype="pdf") as vector_pdf,
            ):
                target.insert_pdf(vector_pdf)
            page = target[-1]
            for box in boxes[index]:
                text = box.text.replace("\u00a0", " ")
                font = max(fonts, key=lambda item: sum(bool(item.has_glyph(ord(c))) for c in text))
                writer = _pdf.TextWriter(page.rect)
                origin = _pdf.Point(box.position_x * 0.75, (box.position_y + box.baseline) * 0.75)
                writer.append(origin, text, font=font, fontsize=box.style["font_size"] * 0.75)
                width = writer.text_rect.width
                scale = box.width * 0.75 / width if width > 0 and box.width else 1
                writer.write_text(page, render_mode=3, morph=(origin, _pdf.Matrix(scale, 1)))
            for link in original_page.get_links():
                if link["kind"] in {_pdf.LINK_URI, _pdf.LINK_GOTO}:
                    page.insert_link(
                        {key: value for key, value in link.items() if key not in {"xref", "id"}}
                    )
        target.set_metadata(original.metadata)
        toc = original.get_toc()
        if toc:
            target.set_toc(toc)
        target.subset_fonts()
        target.save(output_path, garbage=4, deflate=True)
    finally:
        target.close()
        original.close()
