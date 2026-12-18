"""
Step 4 - Web interface (Gradio): upload a document, chat with it, see the sources.

Supported: PDF, PowerPoint (.pptx), Word (.docx), text (.txt, .md).

Run:  python -m app.ui      then open http://127.0.0.1:7860
"""

import hashlib
import os
import re
from typing import List, Optional

import gradio as gr

from app.generation.generator import OLLAMA_MODEL, OllamaLLM, answer_question
from app.ingestion.ingest import SUPPORTED, ingest, unit_for
from app.retrieval.reranker import load_reranker
from app.retrieval.retriever import Retriever, load_encoder

CACHE_DIR = os.environ.get("INDEX_CACHE", ".cache/index")

# Loaded lazily, once per process, and shared by all users/sessions.
# Tests replace these factories with fakes.
_encoder = None
_reranker = None
_reranker_loaded = False
make_encoder = load_encoder
make_reranker = load_reranker   # returns None if it can't load; the app still works
make_llm = OllamaLLM


def get_encoder():
    global _encoder
    if _encoder is None:
        _encoder = make_encoder()
    return _encoder


def get_reranker():
    global _reranker, _reranker_loaded
    if not _reranker_loaded:
        _reranker, _reranker_loaded = make_reranker(), True
    return _reranker


def file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def relabel(text: str, unit: str) -> str:
    """Internally every citation is [p. N]; show [slide N] / [section N] where that fits."""
    if unit == "page":
        return text
    return re.sub(r"\[p\. ", f"[{unit} ", text)


# ------------------------------------------------------------- handlers ---

def index_pdf(path: Optional[str]):
    """Upload handler -> (status markdown, retriever for this session, cleared chat, cleared sources)."""
    if not path:
        return "Upload a document to start.", None, [], ""

    name = os.path.basename(path)
    cache = os.path.join(CACHE_DIR, file_hash(path))
    retriever = Retriever(encoder=get_encoder())

    try:
        if os.path.exists(os.path.join(cache, "index.faiss")):
            retriever.load(cache)
            how = "loaded from cache"
        else:
            retriever.build(ingest(path))
            retriever.save(cache)
            how = "indexed"
    except Exception as e:  # bad/scanned/corrupt/unsupported file -> show why, don't crash
        return f"**Could not read `{name}`:** {e}", None, [], ""

    retriever.unit = unit_for(path)     # page / slide / section, for display
    units = len({c.page for c in retriever.chunks})
    plural = "" if units == 1 else "s"
    status = (f"**{name}** {how}: {units} {retriever.unit}{plural}, "
              f"{len(retriever.chunks)} chunks. Ask away.")
    return status, retriever, [], ""


def format_checks(answer, unit: str = "page") -> str:
    notes = []
    if answer.corrections:
        notes.append("**Citations corrected:**\n" +
                     "\n".join(f"- {relabel(c, unit)}" for c in answer.corrections))
    if answer.unsupported:
        notes.append(f"**Not backed by any {unit} (check these):**\n" +
                     "\n".join(f"- {u}" for u in answer.unsupported))
    return ("\n\n" + "\n\n".join(notes)) if notes else ""


def format_sources(answer, unit: str = "page") -> str:
    if answer.mode == "summary":
        pages = ", ".join(map(str, answer.cited)) or "all"
        return (f"### Sources\nSummary built from the whole document. "
                f"{unit.title()}s cited: {pages}" + format_checks(answer, unit))
    if not answer.sources:
        return (f"_No relevant passages found in the document._\n\n"
                f"Searched for: `{answer.query}`")
    lines = ["### Sources", f"Searched for: `{answer.query}`"]
    for chunk, score in answer.sources:
        mark = " (cited)" if chunk.page in answer.cited else ""
        snippet = chunk.text[:350] + ("..." if len(chunk.text) > 350 else "")
        lines.append(f"**{unit.title()} {chunk.page}**{mark} | relevance {score:.2f}"
                     f"\n\n> {snippet}")
    if answer.invalid_citations:
        lines.append(f"Warning: the model cited {unit}s not in the sources: "
                     f"{answer.invalid_citations}")
    return "\n\n".join(lines) + format_checks(answer, unit)


def respond(message: str, history: List[dict], retriever, k: int, min_score: float):
    """Chat handler -> (cleared textbox, updated history, sources markdown)."""
    message = (message or "").strip()
    history = list(history or [])
    if not message:
        return "", history, gr.skip()
    past = list(history)   # conversation before this message, for follow-up questions
    history.append({"role": "user", "content": message})

    if retriever is None:
        history.append({"role": "assistant", "content": "Please upload a document first."})
        return "", history, ""

    try:
        ans = answer_question(message, retriever, make_llm(),
                              k=int(k), min_score=float(min_score), history=past,
                              reranker=get_reranker())
        unit = getattr(retriever, "unit", "page")
        reply, sources = relabel(ans.text, unit), format_sources(ans, unit)
    except RuntimeError as e:  # Ollama not running / model missing
        reply, sources = f"Error: {e}", ""

    history.append({"role": "assistant", "content": reply})
    return "", history, sources


# ------------------------------------------------------------------- UI ---

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Chat with your documents") as demo:
        gr.Markdown(
            "# Chat with your documents\n"
            "PDF, PowerPoint, Word or text. Runs 100% locally: MiniLM embeddings + "
            f"hybrid search + reranker + **{OLLAMA_MODEL}** via Ollama. "
            "Answers cite their pages, slides or sections."
        )
        retriever_state = gr.State(None)  # one index per browser session

        with gr.Row():
            with gr.Column(scale=1):
                pdf = gr.File(label="Document (.pdf, .pptx, .docx, .txt, .md)",
                              file_types=list(SUPPORTED), type="filepath")
                status = gr.Markdown("Upload a document to start.")
                with gr.Accordion("Settings", open=False):
                    k = gr.Slider(1, 10, value=6, step=1, label="Chunks to retrieve (k)")
                    min_score = gr.Slider(0.0, 0.8, value=0.25, step=0.05,
                                          label="Minimum relevance")
            with gr.Column(scale=2):
                chat = gr.Chatbot(label="Chat", height=450)
                with gr.Row():
                    box = gr.Textbox(placeholder="Ask a question about the document...",
                                     show_label=False, scale=5)
                    send = gr.Button("Ask", variant="primary", scale=1)
                sources = gr.Markdown()

        pdf.change(index_pdf, inputs=pdf,
                   outputs=[status, retriever_state, chat, sources],
                   show_progress="full")
        for trigger in (box.submit, send.click):
            trigger(respond, inputs=[box, chat, retriever_state, k, min_score],
                    outputs=[box, chat, sources])
    return demo


if __name__ == "__main__":
    build_ui().launch()