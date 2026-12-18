import io

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from app.ingestion.ingest import chunk_pages, clean_text, ingest


def make_pdf(pages_text):
    """Build an in-memory PDF with one string per page."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for text in pages_text:
        y = 800
        for line in text.split("\n"):
            c.drawString(50, y, line)
            y -= 15
        c.showPage()
    c.save()
    buf.seek(0)
    return buf


def test_clean_text_fixes_hyphens_and_whitespace():
    assert clean_text("machine learn-\ning   is\n\nfun") == "machine learning is fun"


def test_page_numbers_are_kept():
    pdf = make_pdf(["The cat sat on the mat.", "", "Dogs like to run."])
    chunks = ingest(pdf)
    assert [c.page for c in chunks] == [1, 3]   # empty page 2 skipped
    assert "Dogs" in chunks[1].text


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_pages([{"page": 1, "text": text}], chunk_size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(c.text) <= 300 + 60 for c in chunks)
    # consecutive chunks share some text (overlap)
    assert chunks[0].text[-20:].split()[-1] in chunks[1].text


def test_long_unbroken_text_is_split():
    chunks = chunk_pages([{"page": 1, "text": "x" * 2000}], chunk_size=500, overlap=50)
    assert all(len(c.text) <= 500 for c in chunks)
    assert len(chunks) >= 4


def test_empty_pdf_raises():
    with pytest.raises(ValueError, match="No text"):
        ingest(make_pdf(["", ""]))


def test_bad_overlap_raises():
    with pytest.raises(ValueError):
        chunk_pages([{"page": 1, "text": "hi"}], chunk_size=100, overlap=100)