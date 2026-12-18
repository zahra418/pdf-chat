"""
Document loaders: turn a file into a list of "units" with clean text.

    {"page": 1, "text": "..."}   one dict per unit

What a unit is depends on the format:
    .pdf          page      (real PDF pages)
    .pptx         slide     (text boxes, tables and speaker notes of each slide)
    .docx         section   (starts at each heading; long parts split ~every 3000 chars)
    .txt / .md    section   (starts at each Markdown heading or after ~3000 chars)

Word and text files have no fixed pages (pages depend on font and screen size),
so they are cut into numbered sections instead. Everything after loading
(chunking, search, citations) works the same for every format.
"""

import os
import re
from typing import BinaryIO, List, Union

SECTION_CHARS = 3000     # max size of a .docx/.txt section before a new one starts

UNITS = {".pdf": "page", ".pptx": "slide", ".docx": "section",
         ".txt": "section", ".md": "section"}
SUPPORTED = tuple(UNITS)


def clean_text(text: str) -> str:
    """Fix common extraction noise."""
    text = re.sub(r"-\n(\w)", r"\1", text)      # re-join hyphenated words
    text = re.sub(r"\s*\n\s*", " ", text)        # line breaks -> spaces
    text = re.sub(r"\s{2,}", " ", text)          # collapse whitespace
    return text.strip()


def unit_for(path: str) -> str:
    return UNITS.get(os.path.splitext(path)[1].lower(), "page")


def _numbered(texts: List[str]) -> List[dict]:
    """Keep the original numbering (slide 5 stays 5) but drop empty units."""
    return [{"page": i, "text": clean_text(t)} for i, t in enumerate(texts, start=1)
            if clean_text(t)]


def _split_sections(blocks: List[tuple]) -> List[str]:
    """
    blocks: [(is_heading, text), ...] in reading order.
    A heading starts a new section; so does reaching SECTION_CHARS.
    """
    sections, current = [], []
    size = 0
    for is_heading, text in blocks:
        text = text.strip()
        if not text:
            continue
        if current and (is_heading or size + len(text) > SECTION_CHARS):
            sections.append("\n".join(current))
            current, size = [], 0
        current.append(text)
        size += len(text)
    if current:
        sections.append("\n".join(current))
    return sections


# ------------------------------------------------------------------- PDF ---

def load_pdf(source: Union[str, BinaryIO]) -> List[dict]:
    from pypdf import PdfReader
    reader = PdfReader(source)
    return _numbered([page.extract_text() or "" for page in reader.pages])


# ------------------------------------------------------------ PowerPoint ---

def _shape_texts(shape) -> List[str]:
    out = []
    if shape.shape_type == 6:                    # group: look inside
        for s in shape.shapes:
            out += _shape_texts(s)
    if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
        out.append(shape.text_frame.text)
    if getattr(shape, "has_table", False) and shape.has_table:
        for row in shape.table.rows:
            out.append(" | ".join(cell.text for cell in row.cells))
    return out


def load_pptx(path: str) -> List[dict]:
    from pptx import Presentation
    slides = []
    for slide in Presentation(path).slides:
        parts = []
        for shape in slide.shapes:
            parts += _shape_texts(shape)
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Speaker notes: {notes}")
        slides.append("\n".join(parts))
    return _numbered(slides)


# ------------------------------------------------------------------ Word ---

def load_docx(path: str) -> List[dict]:
    from docx import Document
    from docx.table import Table

    blocks = []
    for item in Document(path).iter_inner_content():   # paragraphs and tables, in order
        if isinstance(item, Table):
            rows = [" | ".join(c.text.strip() for c in row.cells) for row in item.rows]
            blocks.append((False, "\n".join(rows)))
        else:
            style = (item.style.name if item.style is not None else "").lower()
            blocks.append((style.startswith(("heading", "title")), item.text))
    return _numbered(_split_sections(blocks))


# ------------------------------------------------------------------ Text ---

def read_text_file(path: str) -> str:
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "utf-16", "cp1256", "latin-1"):   # cp1256 = Arabic Windows
        try:
            text = raw.decode(enc)
            if enc == "utf-16" and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
                continue    # only trust utf-16 when the file says so
            return text
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def load_txt(path: str) -> List[dict]:
    blocks = []
    for para in re.split(r"\n\s*\n", read_text_file(path)):
        blocks.append((bool(re.match(r"\s*#{1,6}\s", para)), para))
    return _numbered(_split_sections(blocks))


# ------------------------------------------------------------- dispatcher ---

def load_document(source: Union[str, BinaryIO]) -> List[dict]:
    """Load any supported file. A file object (not a path) is treated as a PDF."""
    if not isinstance(source, str):
        units = load_pdf(source)
    else:
        ext = os.path.splitext(source)[1].lower()
        if ext == ".doc":
            raise ValueError("Old .doc files aren't supported. Open it in Word and "
                             "save it as .docx (or export it to PDF).")
        if ext == ".ppt":
            raise ValueError("Old .ppt files aren't supported. Open it in PowerPoint "
                             "and save it as .pptx (or export it to PDF).")
        loader = {".pdf": load_pdf, ".pptx": load_pptx, ".docx": load_docx,
                  ".txt": load_txt, ".md": load_txt}.get(ext)
        if loader is None:
            raise ValueError(f"Unsupported file type '{ext}'. "
                             f"Supported: {', '.join(SUPPORTED)}")
        units = loader(source)

    if not units:
        raise ValueError("No text found in this file. If it's a scanned PDF or "
                         "slides made of images, it needs OCR.")
    return units
