"""
Step 1 - Ingestion: PDF -> clean text per page -> overlapping chunks.

Each chunk remembers which page it came from, so the final answer
can cite its sources ("see page 4").
"""

import re
from dataclasses import dataclass
from typing import BinaryIO, List, Union

from pypdf import PdfReader


@dataclass
class Chunk:
    text: str
    page: int        # 1-based page number
    chunk_id: int


def clean_text(text: str) -> str:
    """Fix common PDF extraction noise."""
    text = re.sub(r"-\n(\w)", r"\1", text)      # re-join hyphenated words
    text = re.sub(r"\s*\n\s*", " ", text)        # line breaks -> spaces
    text = re.sub(r"\s{2,}", " ", text)          # collapse whitespace
    return text.strip()


def load_pdf(source: Union[str, BinaryIO]) -> List[dict]:
    """Return [{'page': 1, 'text': '...'}, ...], skipping empty pages."""
    reader = PdfReader(source)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append({"page": i, "text": text})
    if not pages:
        raise ValueError(
            "No text found in this PDF. It may be a scanned image (needs OCR)."
        )
    return pages


def chunk_pages(pages: List[dict], chunk_size: int = 800,
                overlap: int = 150) -> List[Chunk]:
    """
    Split each page into ~chunk_size-character chunks with overlap.

    Splits on sentence boundaries where possible so chunks don't cut
    sentences in half. Overlap keeps context that spans a boundary.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: List[Chunk] = []
    for p in pages:
        sentences = re.split(r"(?<=[.!?])\s+", p["text"])
        current = ""
        for sent in sentences:
            # a single very long "sentence" (tables, lists) gets hard-split
            while len(sent) > chunk_size:
                head, sent = sent[:chunk_size], sent[chunk_size - overlap:]
                if current:
                    chunks.append(Chunk(current.strip(), p["page"], len(chunks)))
                    current = ""
                chunks.append(Chunk(head.strip(), p["page"], len(chunks)))

            if len(current) + len(sent) + 1 <= chunk_size:
                current = f"{current} {sent}" if current else sent
            else:
                chunks.append(Chunk(current.strip(), p["page"], len(chunks)))
                tail = current[-overlap:]
                # start the overlap at a word boundary
                tail = tail[tail.find(" ") + 1:] if " " in tail else tail
                current = f"{tail} {sent}"
        if current.strip():
            chunks.append(Chunk(current.strip(), p["page"], len(chunks)))
    return chunks


def ingest(source: Union[str, BinaryIO], chunk_size: int = 800,
           overlap: int = 150) -> List[Chunk]:
    return chunk_pages(load_pdf(source), chunk_size, overlap)


if __name__ == "__main__":
    import sys
    for c in ingest(sys.argv[1])[:5]:
        print(f"[page {c.page} | chunk {c.chunk_id} | {len(c.text)} chars]")
        print(c.text[:200], "...\n")