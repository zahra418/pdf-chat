"""
Step 3 - Generation: question (+ chat history) -> Qwen (local, via Ollama) -> answer with page citations.

Flow for every message:
    1. UNDERSTAND  Qwen rewrites the message into a standalone search query
                   (uses chat history, fixes typos) and detects the intent:
                   "summary" (whole document) or "question" (specific fact).
    2a. SUMMARY    map-reduce over ALL chunks: summarize page groups, then
                   combine. Cached, so asking again is instant.
    2b. QUESTION   search with the rewritten AND original query, merge,
                   then Qwen answers only from those sources, citing [p. N].
    3. CHECK       cited pages are verified against the pages actually given.
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Tuple

import requests

from app.generation.citations import checker_for
from app.ingestion.ingest import Chunk
from app.retrieval.reranker import Reranker
from app.retrieval.retriever import STOPWORDS, tokenize, words

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

NOT_FOUND = "I couldn't find that in the document."
HISTORY_TURNS = 6            # how many past messages the rewriter sees
SUMMARY_GROUP_CHARS = 6000   # text per map step (fits Qwen's context comfortably)
CANDIDATES = 20             # chunks the first search hands to the reranker
RERANK_MIN = float(os.environ.get("RERANK_MIN", "0.05"))  # reranker relevance cut-off (0..1)

ANSWER_PROMPT = f"""You answer questions about a PDF using ONLY the sources given.

Rules:
- Use only the sources. No outside knowledge.
- Cite the page after each fact in exactly this format: [p. 3]
- Include EVERY relevant point from ALL sources. Topics often continue across
  pages (e.g. "Part (1)" and "Part (2)"): cover all parts, not just the first.
- If the sources answer only part of the question, answer that part.
- If the user asks to explain, explain in your own simple words, still citing pages.
- If the sources do not answer it at all, reply exactly: "{NOT_FOUND}"
- Never comment on the question's clarity and never ask for clarification.
- Be clear and concise. Use bullet points for lists. Reply in the language of the question."""

REWRITE_PROMPT = """You prepare a user's message for searching inside a PDF.
Reply with JSON only, in this shape: {"intent": "summary" or "question", "query": "..."}

intent:
- "summary" if the user wants an overview of the WHOLE document
  (e.g. "summarize this", "what is this pdf about", "main topics", "give me an overview").
- otherwise "question". If the message mentions any specific topic, term or concept,
  it is ALWAYS "question", even if it also says "pdf", "explain" or "according to".

query: a standalone search query.
- Use the conversation to resolve vague follow-ups
  (e.g. after talk of an introduction, "intro about what" -> "introduction topic of the document").
- Fix spelling mistakes. Keep the important keywords. Do not answer the question.
- Drop filler words that are not in the document's content, such as
  "according to the pdf", "explain", "tell me", "what is", "when does it talk about".
  Example: "can u explain the main causes of inflaton in this pdf" -> "main causes of inflation"."""

MAP_PROMPT = """Summarize the following part of a document in 3-6 short bullet points.
Cite pages after each point in exactly this format: [p. 3]. Use only the given text."""

REDUCE_PROMPT = """You are given partial summaries of one document, in page order.
Write the final summary:
1. One or two sentences saying what the document is about overall.
2. The key topics as bullet points, keeping the [p. N] citations exactly as given.
Cover EVERY topic from EVERY partial summary (merge duplicates, do not drop topics).
Do not invent anything that is not in the partial summaries."""

SUMMARY_HINT = re.compile(
    r"sum+[ae]?r[iy]|overview|tl;?dr|main (idea|point|topic)|(what|whats|what's).{0,20}"
    r"\b(pdf|document|file|it)\b.{0,15}about|(pdf|document) (is )?talking about", re.I)

# Words people use when asking for a summary. They are request words, not topics.
SUMMARY_REQUEST_WORDS = set(tokenize(
    "summary summarize summarise overview about talk talking cover covers main topic "
    "topics idea ideas point points content contents describe whole entire general "
    "brief briefly tldr key subject"))


def names_specific_topic(question: str, retriever) -> bool:
    """
    True if the message mentions a word that appears in the PDF itself
    (after typo fixing), other than filler and summary-request words.
    "summarize this pdf" -> False.  "explain the <any term from the PDF>" -> True.
    """
    speller = getattr(retriever, "speller", None)
    if speller is None:
        return False
    for w in words(speller.fix(question)):
        if w in STOPWORDS or len(w) < 3 or w.isdigit():
            continue
        if set(tokenize(w)) <= SUMMARY_REQUEST_WORDS:
            continue
        if w in speller.vocab:
            return True
    return False


# ------------------------------------------------------------------ LLM ---

class LLM(Protocol):
    """Anything with .chat(system, user, json_mode=False) -> str."""
    def chat(self, system: str, user: str, json_mode: bool = False) -> str: ...


class OllamaLLM:
    """Talks to a local Ollama server. Run `ollama pull qwen2.5:7b` first."""

    def __init__(self, model: str = OLLAMA_MODEL, url: str = OLLAMA_URL,
                 temperature: float = 0.1, timeout: int = 300):
        self.model, self.url = model, url.rstrip("/")
        self.temperature, self.timeout = temperature, timeout

    def chat(self, system: str, user: str, json_mode: bool = False) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": self.temperature, "num_ctx": 8192},
        }
        if json_mode:
            payload["format"] = "json"   # Ollama forces valid JSON output
        try:
            r = requests.post(f"{self.url}/api/chat", json=payload, timeout=self.timeout)
        except requests.ConnectionError:
            raise RuntimeError(
                f"Can't reach Ollama at {self.url}. Is it running? Try: ollama serve"
            )
        if r.status_code == 404:
            raise RuntimeError(
                f"Model '{self.model}' not found. Run: ollama pull {self.model}"
            )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


# ------------------------------------------------------- understanding ---

def format_history(history: Optional[List[Dict]]) -> str:
    lines = []
    for msg in (history or [])[-HISTORY_TURNS:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = msg.get("content")
        if isinstance(content, list):   # Gradio 6 may send [{"type": "text", "text": ...}]
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        if isinstance(content, str) and content.strip():
            lines.append(f"{role}: {content[:500]}")
    return "\n".join(lines)


def understand(question: str, history: Optional[List[Dict]], llm: LLM) -> Tuple[str, str]:
    """Return (intent, search_query). Falls back to simple rules if the LLM output is bad."""
    convo = format_history(history)
    user = (f"Conversation so far:\n{convo}\n\n" if convo else "") + f"Latest message: {question}"
    try:
        data = json.loads(llm.chat(REWRITE_PROMPT, user, json_mode=True))
        intent = "summary" if data.get("intent") == "summary" else "question"
        query = str(data.get("query") or "").strip() or question
        return intent, query
    except (ValueError, AttributeError, TypeError):
        return ("summary" if SUMMARY_HINT.search(question) else "question"), question


# -------------------------------------------------------------- prompt ---

def build_prompt(question: str, hits: List[Tuple[Chunk, float]],
                 history: Optional[List[Dict]] = None) -> str:
    in_order = sorted(hits, key=lambda h: (h[0].page, h[0].chunk_id))  # read like the PDF
    sources = "\n\n".join(f"[p. {c.page}]\n{c.text}" for c, _ in in_order)
    convo = format_history(history)
    convo = f"Conversation so far (for context only):\n{convo}\n\n" if convo else ""
    return f"Sources:\n\n{sources}\n\n{convo}Question: {question}\nAnswer:"


_CITE = re.compile(r"\[(?:source\s*[-:]\s*)?(?:p\.?|pages?|pp\.?)\s*(\d[^\]]*)\]", re.I)


def cited_pages(answer: str) -> List[int]:
    """Page numbers from [p. 3], [p. 3, 5], [p. 3, p. 5], [page 3], [Source - page 3], [pp. 3-4]..."""
    pages = set()
    for group in _CITE.findall(answer):
        for a, b in re.findall(r"(\d+)\s*[-–]\s*(\d+)", group):
            pages.update(range(int(a), int(b) + 1))
        pages.update(int(n) for n in re.findall(r"\d+", group))
    return sorted(pages)


def normalize_citations(answer: str) -> str:
    """Rewrite odd citation styles (e.g. [Source - page 1]) to [p. 1]."""
    return re.sub(r"\[(?:source\s*[-:]\s*)?(?:page|pages)\s*([\d,\s\-–]+)\]",
                  lambda m: f"[p. {m.group(1).strip()}]", answer, flags=re.I)


# -------------------------------------------------------------- answer ---

@dataclass
class Answer:
    text: str
    sources: List[Tuple[Chunk, float]] = field(default_factory=list)
    cited: List[int] = field(default_factory=list)
    invalid_citations: List[int] = field(default_factory=list)  # pages not in the sources
    mode: str = "question"        # "question" or "summary"
    query: str = ""               # the search query actually used
    corrections: List[str] = field(default_factory=list)   # citations fixed by the checker
    unsupported: List[str] = field(default_factory=list)   # lines no page backs up

    @property
    def found(self) -> bool:
        return self.text != NOT_FOUND


def _check_citations(text: str, allowed_pages: set) -> Tuple[List[int], List[int]]:
    pages = cited_pages(text)
    return ([p for p in pages if p in allowed_pages],
            [p for p in pages if p not in allowed_pages])


def merged_search(retriever, queries: List[str], k: int,
                  min_score: float) -> List[Tuple[Chunk, float]]:
    """
    Search with several phrasings, best phrasing first (the cleaned-up query).
    Results from the first query keep their hybrid ranking; later queries only
    fill remaining slots with chunks not found yet. Returns up to k.
    """
    out: List[Tuple[Chunk, float]] = []
    seen = set()
    for q in dict.fromkeys(q for q in queries if q.strip()):   # unique, keep order
        for chunk, score in retriever.search(q, k=k, min_score=min_score):
            if chunk.chunk_id not in seen and len(out) < k:
                seen.add(chunk.chunk_id)
                out.append((chunk, score))
    return out


def gather_sources(question: str, query: str, retriever, reranker: Optional[Reranker],
                   k: int, min_score: float) -> List[Tuple[Chunk, float]]:
    """
    1. wide hybrid search (meaning + keywords) for candidates
    2. add the pages next to the best candidates (topics continue across slides)
    3. reranker scores every candidate against the question and keeps only
       relevant ones, so keyword-only matches and unrelated neighbors drop out.
    Without a reranker, falls back to: top k + neighbors.
    """
    candidates = merged_search(retriever, [query, question], max(k * 3, CANDIDATES),
                               min_score)
    if not candidates:
        return []
    if reranker is None:
        return retriever.with_neighbors(query, candidates[:k])

    candidates = retriever.with_neighbors(query, candidates, top_n=3)
    scores = reranker.score(query, [c.text for c, _ in candidates])
    ranked = sorted(zip((c for c, _ in candidates), scores), key=lambda x: -x[1])
    return [(c, s) for c, s in ranked if s >= RERANK_MIN][:k]


def verify(text: str, chunks, retriever) -> Tuple[str, List[str], List[str]]:
    """Fix citations that point to the wrong page (see app/citations.py)."""
    bm25 = getattr(retriever, "bm25", None)
    if bm25 is None or not chunks:
        return text, [], []
    return checker_for(chunks, bm25.idf).check(text)


def summarize_document(retriever, llm: LLM) -> Answer:
    """Map-reduce summary of the whole PDF, cached on the retriever."""
    cached = getattr(retriever, "summary_cache", None)
    if cached is not None:
        return cached

    # group chunks in page order, ~SUMMARY_GROUP_CHARS each
    groups, current, size = [], [], 0
    for c in sorted(retriever.chunks, key=lambda c: (c.page, c.chunk_id)):
        if current and size + len(c.text) > SUMMARY_GROUP_CHARS:
            groups.append(current)
            current, size = [], 0
        current.append(c)
        size += len(c.text)
    if current:
        groups.append(current)

    def as_text(chunks):
        return "\n\n".join(f"[p. {c.page}]\n{c.text}" for c in chunks)

    if len(groups) == 1:   # short PDF: one call is enough
        text = llm.chat(REDUCE_PROMPT, f"Document:\n\n{as_text(groups[0])}")
    else:
        partials = [llm.chat(MAP_PROMPT, as_text(g)) for g in groups]
        text = llm.chat(REDUCE_PROMPT, "Partial summaries:\n\n" + "\n\n".join(partials))

    # page numbers drift when partial summaries are merged -> check against every page
    text, corrections, unsupported = verify(normalize_citations(text),
                                            retriever.chunks, retriever)
    cited, invalid = _check_citations(text, {c.page for c in retriever.chunks})
    ans = Answer(text=text, cited=cited, invalid_citations=invalid, mode="summary",
                 query="(whole document)", corrections=corrections,
                 unsupported=unsupported)
    retriever.summary_cache = ans
    return ans


def answer_question(question: str, retriever, llm: LLM, k: int = 6,
                    min_score: float = 0.25,
                    history: Optional[List[Dict]] = None,
                    reranker: Optional[Reranker] = None) -> Answer:
    intent, query = understand(question, history, llm)

    # Safety check on the LLM's decision: a message that names a topic from the
    # PDF is a question about that topic, not a request to summarize everything.
    if intent == "summary" and names_specific_topic(question, retriever):
        intent = "question"

    if intent == "summary":
        return summarize_document(retriever, llm)

    hits = gather_sources(question, query, retriever, reranker, k, min_score)
    if not hits:   # nothing relevant -> don't let the model guess
        return Answer(text=NOT_FOUND, query=query)

    text = normalize_citations(llm.chat(ANSWER_PROMPT, build_prompt(question, hits, history)))
    if NOT_FOUND.lower().rstrip(".") in text.lower():
        return Answer(text=NOT_FOUND, sources=hits, query=query)

    text, corrections, unsupported = verify(text, [c for c, _ in hits], retriever)
    cited, invalid = _check_citations(text, {c.page for c, _ in hits})
    return Answer(text=text, sources=hits, cited=cited, invalid_citations=invalid,
                  query=query, corrections=corrections, unsupported=unsupported)


# ----------------------------------------------------------------- CLI ---

if __name__ == "__main__":
    # python -m app.generator my.pdf
    import sys
    from app.ingestion.ingest import ingest
    from app.retrieval.retriever import Retriever

    retriever = Retriever()
    retriever.build(ingest(sys.argv[1]))
    llm = OllamaLLM()
    from app.retrieval.reranker import load_reranker
    reranker = load_reranker()
    print(f"Indexed {len(retriever.chunks)} chunks. Model: {llm.model}")
    print("Ask a question (empty line to quit).\n")

    history: List[Dict] = []
    while True:
        q = input("You: ").strip()
        if not q:
            break
        ans = answer_question(q, retriever, llm, history=history, reranker=reranker)
        print(f"\nQwen: {ans.text}")
        print(f"(searched for: {ans.query})")
        if ans.sources:
            print("Sources: " + ", ".join(f"p.{c.page} ({s:.2f})" for c, s in ans.sources))
        for c in ans.corrections:
            print(f"Citation fixed: {c}")
        for u in ans.unsupported:
            print(f"Not backed by any page: {u}")
        print()
        history += [{"role": "user", "content": q},
                    {"role": "assistant", "content": ans.text}]
