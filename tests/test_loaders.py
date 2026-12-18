"""Loader tests: each format is generated on the fly, no sample files needed."""

import pytest
from docx import Document
from pptx import Presentation
from pptx.util import Inches

from app.ingestion.ingest import ingest
from app.ingestion.loaders import load_document, unit_for


def make_pptx(path, slides):
    """slides: list of dicts {title, body, table, notes} (all optional)."""
    prs = Presentation()
    for s in slides:
        slide = prs.slides.add_slide(prs.slide_layouts[5 if "table" in s else 1])
        if s.get("title"):
            slide.shapes.title.text = s["title"]
        if s.get("body"):
            slide.placeholders[1].text = s["body"]
        if s.get("table"):
            rows = s["table"]
            shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(1), Inches(2),
                                           Inches(6), Inches(2))
            for r, row in enumerate(rows):
                for c, val in enumerate(row):
                    shape.table.cell(r, c).text = val
        if s.get("notes"):
            slide.notes_slide.notes_text_frame.text = s["notes"]
    prs.save(path)
    return str(path)


def test_pptx_slides_tables_and_notes(tmp_path):
    path = make_pptx(tmp_path / "deck.pptx", [
        {"title": "Photosynthesis", "body": "Plants turn sunlight into energy.",
         "notes": "Mention chloroplasts here."},
        {},                                                   # empty slide 2
        {"title": "Prices", "table": [["Fruit", "Price"], ["Apple", "3 AED"]]},
    ])
    units = load_document(path)
    assert [u["page"] for u in units] == [1, 3]               # numbering kept, empty skipped
    assert "Speaker notes: Mention chloroplasts" in units[0]["text"]
    assert "Apple | 3 AED" in units[1]["text"]
    assert unit_for(path) == "slide"


def test_docx_sections_split_at_headings(tmp_path):
    doc = Document()
    doc.add_heading("Introduction", level=1)
    doc.add_paragraph("This report covers solar energy.")
    doc.add_heading("Costs", level=1)
    doc.add_paragraph("Panels are getting cheaper.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Year", "Cost"
    table.cell(1, 0).text, table.cell(1, 1).text = "2024", "Low"
    path = str(tmp_path / "report.docx")
    doc.save(path)

    units = load_document(path)
    assert len(units) == 2
    assert units[0]["text"].startswith("Introduction") and "solar" in units[0]["text"]
    assert "Costs" in units[1]["text"] and "2024 | Low" in units[1]["text"]
    assert unit_for(path) == "section"


def test_docx_without_headings_splits_by_size(tmp_path):
    doc = Document()
    for i in range(40):
        doc.add_paragraph(f"Paragraph {i} " + "word " * 30)
    path = str(tmp_path / "long.docx")
    doc.save(path)
    units = load_document(path)
    assert len(units) > 1 and all(len(u["text"]) <= 3300 for u in units)


def test_txt_and_markdown(tmp_path):
    md = tmp_path / "notes.md"
    md.write_text("# Part one\n\nCats sleep a lot.\n\n# Part two\n\nDogs like walks.",
                  encoding="utf-8")
    units = load_document(str(md))
    assert len(units) == 2 and "Dogs" in units[1]["text"]

    arabic = tmp_path / "ar.txt"
    arabic.write_bytes("مرحبا بالعالم. هذا نص تجريبي.".encode("cp1256"))
    assert "مرحبا" in load_document(str(arabic))[0]["text"]


def test_utf8_with_bom(tmp_path):
    f = tmp_path / "bom.txt"
    f.write_bytes("﻿Hello there, this is a test.".encode("utf-8"))
    assert load_document(str(f))[0]["text"].startswith("Hello")


@pytest.mark.parametrize("name,msg", [("old.doc", "save it as .docx"),
                                      ("old.ppt", "save it as .pptx"),
                                      ("data.xlsx", "Unsupported")])
def test_unsupported_types_explain_what_to_do(tmp_path, name, msg):
    f = tmp_path / name
    f.write_bytes(b"x")
    with pytest.raises(ValueError, match=msg):
        load_document(str(f))


def test_empty_file_raises(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("   \n\n  ")
    with pytest.raises(ValueError, match="No text"):
        load_document(str(f))


def test_ingest_chunks_any_format(tmp_path):
    path = make_pptx(tmp_path / "d.pptx", [{"title": "A", "body": "Sentence one. " * 100}])
    chunks = ingest(path)
    assert len(chunks) > 1 and all(c.page == 1 for c in chunks)
