"""UI handler tests: fake encoder + fake LLM, real PDF parsing, real FAISS."""

import gradio as gr
import pytest

from app import ui
from tests.test_ingest import make_pdf
from tests.test_retriever import FakeEncoder


class FakeLLM:
    reply = "Plants turn sunlight into energy [p. 1]."

    def chat(self, system, user, json_mode=False):
        return self.reply


class DownLLM:
    def chat(self, system, user, json_mode=False):
        raise RuntimeError("Can't reach Ollama. Try: ollama serve")


@pytest.fixture(autouse=True)
def fakes(monkeypatch, tmp_path):
    monkeypatch.setattr(ui, "_encoder", None)
    monkeypatch.setattr(ui, "make_encoder", FakeEncoder)
    monkeypatch.setattr(ui, "make_llm", FakeLLM)
    monkeypatch.setattr(ui, "_reranker_loaded", False)
    monkeypatch.setattr(ui, "make_reranker", lambda: None)
    monkeypatch.setattr(ui, "CACHE_DIR", str(tmp_path / "cache"))


@pytest.fixture
def pdf_path(tmp_path):
    path = tmp_path / "plants.pdf"
    path.write_bytes(make_pdf([
        "Photosynthesis lets plants turn sunlight into energy.",
        "The French Revolution began in 1789.",
    ]).read())
    return str(path)


def test_index_then_cache(pdf_path):
    status, retriever, chat, _ = ui.index_pdf(pdf_path)
    assert "indexed" in status and "2 pages" in status and chat == []
    assert retriever is not None
    status2, retriever2, _, _ = ui.index_pdf(pdf_path)
    assert "loaded from cache" in status2
    assert len(retriever2.chunks) == len(retriever.chunks)


def test_no_file():
    status, retriever, _, _ = ui.index_pdf(None)
    assert retriever is None and "Upload" in status


def test_bad_pdf_shows_error(tmp_path):
    bad = tmp_path / "scan.pdf"
    bad.write_bytes(make_pdf(["", ""]).read())
    status, retriever, _, _ = ui.index_pdf(str(bad))
    assert retriever is None and "Could not read" in status


def test_chat_answers_with_sources(pdf_path):
    _, retriever, _, _ = ui.index_pdf(pdf_path)
    box, history, sources = ui.respond("how do plants use sunlight", [], retriever, 4, 0.1)
    assert box == ""
    assert history[0] == {"role": "user", "content": "how do plants use sunlight"}
    assert "[p. 1]" in history[1]["content"]
    assert "Page 1** (cited)" in sources


def test_chat_before_upload():
    _, history, _ = ui.respond("hello", [], None, 4, 0.25)
    assert "upload a document" in history[-1]["content"]


def test_chat_when_ollama_down(monkeypatch, pdf_path):
    monkeypatch.setattr(ui, "make_llm", DownLLM)
    _, retriever, _, _ = ui.index_pdf(pdf_path)
    _, history, _ = ui.respond("plants sunlight", [], retriever, 4, 0.1)
    assert "ollama serve" in history[-1]["content"]


def test_empty_message_ignored():
    box, history, _ = ui.respond("   ", [], None, 4, 0.25)
    assert history == []


def test_ui_builds():
    assert isinstance(ui.build_ui(), gr.Blocks)


def test_follow_up_sends_history(monkeypatch, pdf_path):
    seen = []

    class Spy(FakeLLM):
        def chat(self, system, user, json_mode=False):
            seen.append(user)
            return super().chat(system, user, json_mode)

    monkeypatch.setattr(ui, "make_llm", Spy)
    _, retriever, _, _ = ui.index_pdf(pdf_path)
    _, history, _ = ui.respond("how do plants use sunlight", [], retriever, 4, 0.1)
    seen.clear()
    ui.respond("tell me more", history, retriever, 4, 0.0)
    assert "how do plants use sunlight" in seen[0]   # rewriter saw the earlier question


def test_summary_request(pdf_path):
    _, retriever, _, _ = ui.index_pdf(pdf_path)
    _, history, sources = ui.respond("sumrize this pdf for me", [], retriever, 4, 0.25)
    assert "[p. 1]" in history[-1]["content"]
    assert "whole document" in sources


def test_pptx_upload_uses_slide_labels(tmp_path):
    from tests.test_loaders import make_pptx
    path = make_pptx(tmp_path / "deck.pptx", [
        {"title": "Plants", "body": "Photosynthesis lets plants turn sunlight into energy."},
        {"title": "History", "body": "The French Revolution began in 1789."},
    ])
    status, retriever, _, _ = ui.index_pdf(path)
    assert "2 slides" in status
    _, history, sources = ui.respond("how do plants use sunlight", [], retriever, 4, 0.1)
    assert "[slide 1]" in history[-1]["content"] and "[p. 1]" not in history[-1]["content"]
    assert "**Slide 1**" in sources


def test_txt_upload(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("Photosynthesis lets plants turn sunlight into energy and grow.")
    status, retriever, _, _ = ui.index_pdf(str(f))
    assert retriever is not None and "1 section," in status
