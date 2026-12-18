"""
Step 1 - Ingestion: document -> clean text per unit -> overlapping chunks.

Supported: PDF (pages), PowerPoint .pptx (slides), Word .docx and .txt/.md (sections).
Reading each format lives in app/loaders.py; this file only does chunking.

Each chunk remembers which page/slide/section it came from, so the final
answer can cite its sources. Internally that number is always `page`.
"""

import re
from dataclasses import dataclass
from typing import BinaryIO, List, Union

from app.ingestion.loaders import SUPPORTED, clean_text, load_document, unit_for  # noqa: F401


@dataclass
class Chunk:
    text: str
    page: int        # 1-based page / slide / section number
    chunk_id: int


def chunk_pages(pages: List[dict], chunk_size: int = 800,
                overlap: int = 150) -> List[Chunk]:
    """
    Split each unit into ~chunk_size-character chunks with overlap.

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
    """Path to a .pdf/.pptx/.docx/.txt/.md file (or a PDF file object) -> chunks."""
    return chunk_pages(load_document(source), chunk_size, overlap)


if __name__ == "__main__":
    # python -m app.ingest my_file.pptx
    import sys
    path = sys.argv[1]
    chunks = ingest(path)
    unit = unit_for(path)
    units = sorted({c.page for c in chunks})
    print(f"{len(chunks)} chunks from {len(units)} {unit}s: {units}\n")
    for c in chunks:
        print(f"[{unit} {c.page} | chunk {c.chunk_id} | {len(c.text)} chars]")
        print(c.text[:200], "...\n")
