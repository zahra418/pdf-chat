"""
Generator tests use a scripted fake LLM and the fake encoder from test_retriever,
so they need neither Ollama nor the MiniLM download.
"""

import json

import pytest
import requests

from app.generation import generator
from app.generation.generator import (NOT_FOUND, OllamaLLM, answer_question, build_prompt,
                           cited_pages, format_history, merged_search,
                           normalize_citations, understand)
from app.retrieval.retriever import Retriever
from tests.test_retriever import CHUNKS, FakeEncoder


class ScriptedLLM:
    """Returns `rewrite` for JSON (understanding) calls and `reply` for everything else."""

    def __init__(self, reply="", intent="question", query=None, rewrite=None):
        self.reply, self.calls = reply, []
        self.rewrite = rewrite if rewrite is not None else json.dumps(
            {"intent": intent, "query": query or ""})

    def chat(self, system, user, json_mode=False):
        self.calls.append({"system": system, "user": user, "json": json_mode})
        return self.rewrite if json_mode else self.reply

    @property
    def answer_calls(self):
        return [c for c in self.calls if not c["json"]]


@pytest.fixture
def retriever():
    r = Retriever(encoder=FakeEncoder())
    r.build(CHUNKS)
    return r


# ---- citations -------------------------------------------------------------

def test_cited_pages_many_styles():
    text = ("a [p. 1]. b [p.4] c [P. 1, 4]. d [page 6] e [Source - page 7] "
            "f [pp. 8-10] g [p. 12, p. 14] h [p. 15-17]")
    assert cited_pages(text) == [1, 4, 6, 7, 8, 9, 10, 12, 14, 15, 16, 17]
    assert cited_pages("no citations here") == []


def test_normalize_citations():
    assert normalize_citations("Intro [Source - page 1].") == "Intro [p. 1]."
    assert normalize_citations("x [page 3]") == "x [p. 3]"


def test_prompt_contains_sources_history_and_question():
    hist = [{"role": "user", "content": "tell me about plants"}]
    prompt = build_prompt("Why?", [(CHUNKS[0], 0.9)], hist)
    assert "[p. 1]" in prompt and CHUNKS[0].text in prompt
    assert "tell me about plants" in prompt and "Why?" in prompt


def test_format_history_handles_gradio_blocks_and_limits():
    hist = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    hist += [{"role": "assistant", "content": f"msg {i}"} for i in range(20)]
    out = format_history(hist)
    assert "hello" not in out          # only the last few turns are kept
    assert "msg 19" in out


# ---- understanding ---------------------------------------------------------

def test_understand_uses_llm_rewrite_and_history():
    llm = ScriptedLLM(intent="question", query="introduction topic of the lecture")
    hist = [{"role": "user", "content": "what is this pdf about"},
            {"role": "assistant", "content": "It starts with an introduction lecture."}]
    intent, query = understand("intro about what", hist, llm)
    assert (intent, query) == ("question", "introduction topic of the lecture")
    assert "introduction lecture" in llm.calls[0]["user"]   # history was sent
    assert llm.calls[0]["json"] is True


@pytest.mark.parametrize("q", ["sumrize this pdf for me", "summarize it",
                               "what this pdf talking about", "what is the document about",
                               "give me an overview"])
def test_understand_fallback_detects_summary(q):
    intent, query = understand(q, None, ScriptedLLM(rewrite="not json at all"))
    assert intent == "summary" and query == q


def test_understand_fallback_question():
    intent, _ = understand("what are the responsibilities", None, ScriptedLLM(rewrite="{oops"))
    assert intent == "question"


# ---- answering -------------------------------------------------------------

def test_grounded_answer_with_citations(retriever):
    llm = ScriptedLLM("Plants turn sunlight into energy [p. 1].", query="plants sunlight")
    ans = answer_question("how do plants use sunlight", retriever, llm, min_score=0.1)
    assert ans.found and ans.cited == [1] and ans.invalid_citations == []
    assert ans.query == "plants sunlight" and len(llm.answer_calls) == 1


def test_rewrite_rescues_typo_query(retriever):
    # original has typos and matches nothing; rewritten query finds page 3
    llm = ScriptedLLM("They use gradient descent [p. 3].",
                      query="neural networks learn weights gradient descent")
    ans = answer_question("how do nueral netwrks lern", retriever, llm, min_score=0.3)
    assert ans.found and ans.sources[0][0].page == 3


def test_merged_search_dedupes_and_first_query_wins(retriever):
    hits = merged_search(retriever, ["French Revolution", "plants sunlight"], k=3,
                         min_score=0.0)
    ids = [c.chunk_id for c, _ in hits]
    assert len(ids) == len(set(ids)) and len(ids) <= 3
    assert hits[0][0].page == 2          # cleaned-up query's best hit stays first


def test_prompt_lists_sources_in_page_order():
    prompt = build_prompt("q", [(CHUNKS[2], 0.9), (CHUNKS[0], 0.5)])
    assert prompt.index("[p. 1]") < prompt.index("[p. 3]")


def test_continuation_page_reaches_the_model():
    from app.ingestion.ingest import Chunk
    slides = [
        Chunk("Kitchen safety rules part one: wash hands and keep knives sharp", 26, 0),
        Chunk("Kitchen safety rules part two: store raw meat low and label leftovers", 27, 1),
        Chunk("Weather station sensors collect temperature and rainfall data daily", 40, 2),
    ]
    r = Retriever(encoder=FakeEncoder())
    r.build(slides)
    llm = ScriptedLLM("Wash hands [p. 26]. Label leftovers [p. 27].",
                      query="wash hands knives")
    ans = answer_question("what are the kitchen safety rules", r, llm, k=1, min_score=0.1)
    sent = llm.answer_calls[0]["user"]
    assert "label leftovers" in sent              # page 27 was given to the model
    assert ans.cited == [26, 27] and ans.invalid_citations == []


def test_odd_citation_style_is_normalized(retriever):
    llm = ScriptedLLM("Plants turn sunlight into energy [Source - page 1].",
                      query="plants sunlight")
    ans = answer_question("plants sunlight", retriever, llm, min_score=0.1)
    assert "[p. 1]" in ans.text and ans.cited == [1]


def test_made_up_page_is_flagged(retriever):
    llm = ScriptedLLM("Plants use sunlight [p. 1] and fly [p. 99].", query="plants sunlight")
    ans = answer_question("plants sunlight", retriever, llm, min_score=0.1)
    # a made-up page is either corrected by the checker or reported as invalid
    assert 99 not in ans.cited
    assert ans.invalid_citations == [99] or ans.corrections


def test_no_relevant_chunks_skips_answer_call(retriever):
    llm = ScriptedLLM("should not be called", query="zebra xylophone")
    ans = answer_question("zebra xylophone", retriever, llm, min_score=0.5)
    assert ans.text == NOT_FOUND and not ans.found
    assert llm.answer_calls == []


def test_model_says_not_found(retriever):
    llm = ScriptedLLM(f'"{NOT_FOUND}"', query="plants sunlight")
    ans = answer_question("plants sunlight", retriever, llm, min_score=0.1)
    assert not ans.found


# ---- summaries -------------------------------------------------------------

def test_summary_short_doc_single_call_and_cached(retriever):
    llm = ScriptedLLM("About science and history.\n- Plants [p. 1]\n- 1789 [p. 2]",
                      intent="summary")
    ans = answer_question("sumrize this pdf for me", retriever, llm)
    assert ans.mode == "summary" and ans.cited == [1, 2]
    assert len(llm.answer_calls) == 1
    every_chunk_sent = llm.answer_calls[0]["user"]
    assert all(c.text in every_chunk_sent for c in CHUNKS)

    again = answer_question("summarize again", retriever, llm)
    assert again is ans and len(llm.answer_calls) == 1   # served from cache


def test_summary_long_doc_map_reduce(monkeypatch, retriever):
    monkeypatch.setattr(generator, "SUMMARY_GROUP_CHARS", 60)   # force several groups
    llm = ScriptedLLM("- point [p. 1]", intent="summary")
    ans = answer_question("what is this pdf about", retriever, llm)
    map_calls = [c for c in llm.answer_calls if c["system"] == generator.MAP_PROMPT]
    reduce_calls = [c for c in llm.answer_calls if c["system"] == generator.REDUCE_PROMPT]
    assert len(map_calls) >= 2 and len(reduce_calls) == 1
    assert ans.mode == "summary"


# ---- Ollama client, with the HTTP call mocked -----------------------------

class FakeResponse:
    def __init__(self, status, data=None):
        self.status_code, self._data = status, data

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def test_ollama_success_and_json_mode(monkeypatch):
    sent = []

    def fake_post(url, json, timeout):
        sent.append(json)
        return FakeResponse(200, {"message": {"content": "  Hello [p. 2]  "}})

    monkeypatch.setattr(generator.requests, "post", fake_post)
    llm = OllamaLLM(model="qwen2.5:7b")
    assert llm.chat("sys", "user") == "Hello [p. 2]"
    assert "format" not in sent[0] and sent[0]["stream"] is False
    llm.chat("sys", "user", json_mode=True)
    assert sent[1]["format"] == "json"


def test_ollama_not_running(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError()
    monkeypatch.setattr(generator.requests, "post", boom)
    with pytest.raises(RuntimeError, match="ollama serve"):
        OllamaLLM().chat("s", "u")


def test_ollama_model_missing(monkeypatch):
    monkeypatch.setattr(generator.requests, "post", lambda *a, **k: FakeResponse(404))
    with pytest.raises(RuntimeError, match="ollama pull"):
        OllamaLLM(model="qwen2.5:7b").chat("s", "u")



# ---- summary vs. topic question ------------------------------------------

from app.generation.generator import names_specific_topic


@pytest.mark.parametrize("q", ["sumrize this pdf for me", "what this pdf talking about",
                               "give me an overview of the document", "what are the main topics"])
def test_real_summary_requests_name_no_topic(retriever, q):
    assert not names_specific_topic(q, retriever)


@pytest.mark.parametrize("q", ["explain what is photosynthesis", "what is the revolution according to the pdf",
                               "explain the nueral netwrks",            # typos, fixed first
                               "summarize the part about plants"])     # summary of one topic
def test_topic_questions_name_a_topic(retriever, q):
    assert names_specific_topic(q, retriever)


def test_llm_summary_label_overridden_for_topic_question(retriever):
    # the model wrongly says "summary"; the message names a topic from the PDF
    llm = ScriptedLLM("Plants turn sunlight into energy [p. 1].", intent="summary",
                      query="photosynthesis")
    ans = answer_question("explain what is photosyntesis", retriever, llm, min_score=0.1)
    assert ans.mode == "question" and ans.cited == [1]


def test_fallback_regex_ignores_it_inside_words():
    from app.generation.generator import SUMMARY_HINT
    assert not SUMMARY_HINT.search("what are the responsibilities")



# ---- reranker ----------------------------------------------------------------

from app.generation.generator import gather_sources


class WordReranker:
    """Fake cross-encoder: relevance = share of query words found in the chunk."""
    def score(self, query, texts):
        q = set(query.lower().split())
        return [len(q & set(t.lower().replace(".", "").split())) / len(q) for t in texts]


def test_reranker_drops_irrelevant_neighbors_and_keyword_noise():
    from app.ingestion.ingest import Chunk
    slides = [
        Chunk("Kitchen safety rules part one: wash hands and keep knives sharp", 10, 0),
        Chunk("Kitchen safety rules part two: store raw meat low and label leftovers", 11, 1),
        Chunk("Weather station power: charge batteries and shut down generators", 12, 2),
        Chunk("The safety of the weather station depends on strong rules", 30, 3),
    ]
    r = Retriever(encoder=FakeEncoder())
    r.build(slides)
    hits = gather_sources("kitchen safety rules", "kitchen safety rules", r,
                          WordReranker(), k=6, min_score=0.0)
    pages = [c.page for c, _ in hits]
    assert 10 in pages and 11 in pages
    assert 12 not in pages                     # neighbor of p.11 but irrelevant
    assert pages == sorted(pages, key=lambda p: -dict((c.page, s) for c, s in hits)[p])


def test_reranker_can_return_nothing(retriever):
    class Never:
        def score(self, query, texts):
            return [0.0] * len(texts)
    llm = ScriptedLLM("should not be called", query="plants")
    ans = answer_question("plants", retriever, llm, min_score=0.0, reranker=Never())
    assert not ans.found and llm.answer_calls == []


# ---- citation checking inside answers -----------------------------------------

def test_wrong_page_is_corrected_in_answer():
    from app.ingestion.ingest import Chunk
    slides = [
        Chunk("Confidentiality: respect the confidentiality of employers and clients", 26, 0),
        Chunk("Intellectual property: protect patents and copyright of employers", 27, 1),
    ]
    r = Retriever(encoder=FakeEncoder())
    r.build(slides)
    llm = ScriptedLLM("- Confidentiality of employers and clients [p. 26]\n"
                      "- Protect patents and copyright [p. 26]", query="confidentiality patents")
    ans = answer_question("what should engineers protect", r, llm, min_score=0.0)
    assert "- Protect patents and copyright [p. 27]" in ans.text
    assert "- Confidentiality of employers and clients [p. 26]" in ans.text
    assert len(ans.corrections) == 1


def test_summary_page_drift_is_corrected(retriever):
    llm = ScriptedLLM("Overview.\n- The French Revolution began in 1789 in Paris [p. 3]",
                      intent="summary")
    ans = answer_question("summarize this pdf", retriever, llm)
    assert "[p. 2]" in ans.text and ans.corrections