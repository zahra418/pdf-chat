# Chat with your documents (local RAG)

![tests](https://github.com/zahra418/pdf-chat/actions/workflows/tests.yml/badge.svg)

Ask questions about your PDFs, slides and documents and get answers that cite the exact page, slide or section they came from. Everything runs **100% locally**: no API keys, and no data leaves your machine.

![Demo](docs/Screenshot 2026-12-19 at 4.06.42 AM.png)

## Features

- **Multiple formats:** PDF (pages), PowerPoint `.pptx` (slides, tables and speaker notes), Word `.docx` and `.txt` / `.md` (sections).
- **Cited answers:** every fact is followed by `[p. 12]`, `[slide 5]` or `[section 3]`.
- **Citation checking in code:** each cited line is checked against the text of the page it cites. Wrong pages are corrected, and claims that no page supports are flagged.
- **Hybrid search:** semantic search (MiniLM + FAISS) combined with keyword search (BM25), so both meaning and exact terms are found.
- **Reranker:** a cross-encoder reads the question and each candidate together and keeps only relevant chunks.
- **Understands follow-ups and typos:** the LLM rewrites each message into a standalone search query using the chat history. Typos are also corrected against the document's own vocabulary.
- **Whole-document summaries:** "summarize this" triggers a map-reduce summary instead of a search. The result is cached.
- **Honest "not found":** if nothing relevant is retrieved, the LLM is not asked at all, so it can't make up an answer.
- **Index caching:** each file is indexed once. Uploading it again loads instantly.

## How it works

```mermaid
flowchart LR
    A[Upload<br/>PDF / PPTX / DOCX / TXT] --> B[Loaders<br/>text per page/slide/section]
    B --> C[Chunking<br/>~800 chars, overlap]
    C --> D[(Index<br/>FAISS + BM25)]

    Q[Question + chat history] --> R[Qwen: understand<br/>rewrite query, detect intent]
    R -->|summary| S[Map-reduce summary<br/>over all chunks]
    R -->|question| H[Hybrid search<br/>meaning + keywords]
    D --> H
    H --> N[+ neighbor pages]
    N --> RR[Cross-encoder reranker]
    RR --> G[Qwen: answer<br/>from sources only]
    G --> V[Citation check<br/>fix wrong pages]
    S --> V
    V --> UI[Answer + sources]
```

| Stage | What happens | Code |
|---|---|---|
| Ingestion | Read each format, clean the text, split into overlapping chunks that remember their page | `app/ingestion/` |
| Retrieval | Hybrid search (FAISS cosine + BM25, merged with Reciprocal Rank Fusion), neighbor pages, cross-encoder reranking, typo fixing | `app/retrieval/` |
| Generation | Query rewriting and intent detection, grounded answering, map-reduce summaries, citation verification | `app/generation/` |
| Interface | Gradio web app: upload, chat, sources panel with relevance scores and citation fixes | `app/ui.py` |

## Results

Measured during development on a 48-page lecture PDF with 28 test questions whose correct pages were checked by hand. The questions include typos, vague phrasing, summary requests, and questions the document can't answer.

| | Result |
|---|---|
| Questions answered correctly (full pipeline) | **25 / 28** |
| Citation precision (cited pages that are correct) | **100%** |
| Irrelevant pages retrieved, without → with reranker | **63% → 30%** |
| Out-of-scope questions ("capital of Japan") | correctly answered "not found" |
| Typical answer time (Qwen 2.5 7B, MacBook) | 2–5 s |

## Tech stack

Python · Gradio · sentence-transformers (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`) · FAISS · BM25 · Snowball stemmer · Ollama + Qwen 2.5 · pypdf · python-pptx · python-docx · pytest

## Getting started

**1. Install Ollama and a model** (from [ollama.com](https://ollama.com/download)):

```bash
ollama pull qwen2.5:7b
```

**2. Install the project:**

```bash
git clone https://github.com/zahra418/pdf-chat.git
cd pdf-chat
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**3. Run it:**

```bash
python -m app.ui
```

Open http://127.0.0.1:7860, upload a document, and start asking.

The first run downloads the embedding and reranker models (about 170 MB in total). After that, everything works offline.

### Or run with Docker

Keep Ollama running on your machine, then:

```bash
docker compose up --build
```

Open http://localhost:7860. The image already contains the embedding and reranker models; only Qwen runs outside it, in Ollama. On Linux, start Ollama with `OLLAMA_HOST=0.0.0.0 ollama serve` so the container can reach it.

## Configuration

Set these as environment variables, e.g. `OLLAMA_MODEL=qwen2.5:3b python -m app.ui`.

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:7b` | Answering model (use `qwen2.5:3b` on 8 GB machines) |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model (e.g. a multilingual one for Arabic) |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker |
| `RERANK_MIN` | `0.05` | Reranker relevance cut-off (0–1) |
| `INDEX_CACHE` | `.cache/index` | Where indexes are stored |

## Command-line tools

```bash
python -m app.ingestion.ingest file.pptx                    # see how a file is read and chunked
python -m app.retrieval.retriever file.pdf "your question"  # search only, no LLM
python -m app.generation.generator file.pdf                 # chat in the terminal
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

100 tests covering every format, search, reranking, citation checking, summaries and the web app. They use small stand-in models, so they run in a few seconds without Ollama or any downloads. GitHub Actions runs them on every push, on Python 3.12 and 3.13.

## Project structure

```
app/
├── ui.py                  Gradio web app
├── ingestion/
│   ├── loaders.py         PDF / PPTX / DOCX / TXT readers
│   └── ingest.py          chunking
├── retrieval/
│   ├── retriever.py       hybrid search, BM25, typo fixing, neighbor pages
│   └── reranker.py        cross-encoder reranker
└── generation/
    ├── generator.py       query understanding, answering, summaries
    └── citations.py       citation verification
tests/                     pytest suite
data/                      sample documents
docs/                      images for this README
```

## Limitations and next steps

- Scanned PDFs and image-only slides need OCR, which isn't supported yet.
- Images and diagrams are ignored; only text is read.
- The default embedding model works best in English. For Arabic, use a multilingual model (e.g. `Qwen3-Embedding`).
- Chat with one document at a time. Searching across several files is a planned feature.
