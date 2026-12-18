"""
Step 2 - Retrieval: chunks -> embeddings (MiniLM, local) + keyword index (BM25) -> hybrid search.

No text generation happens here. Given a question, this returns the most
relevant chunks and their page numbers. Step 3 hands those to Qwen.

Why hybrid?
  * Embeddings (MiniLM + FAISS) match MEANING: "car" ~ "vehicle".
  * BM25 matches exact KEYWORDS: names, acronyms, codes, rare terms.
  Each one misses things the other finds, so we search with both and merge
  the two rankings with Reciprocal Rank Fusion (RRF).

Extras:
  * Typos are fixed against the PDF's own vocabulary (works for any word).
  * Tiny chunks (title slides, slide numbers) are not indexed;
    they match everything a little and push real content down.
  * with_neighbors() adds the pages around the best hits, because slides often
    continue a topic on the next page ("Part (1)" -> "Part (2)").
"""

import difflib
import json
import math
import os
import re
from collections import Counter
from dataclasses import asdict
from typing import Dict, List, Optional, Protocol, Tuple

import faiss
import numpy as np
import snowballstemmer

from app.ingestion.ingest import Chunk

DEFAULT_MODEL = os.environ.get(
    "EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
MIN_CHUNK_WORDS = 6      # shorter chunks (title slides, page numbers) are skipped
RRF_K = 60               # standard Reciprocal Rank Fusion constant
CANDIDATES = 20          # how many results each method contributes before fusing

STOPWORDS = set("""a an the and or of to in on for is are was were be been it this that
these those with as by at from what which who whom how why when where do does did
about according pdf document file please explain tell me give list i you my your
can could should would its into than then there their them they he she we our""".split())


class Encoder(Protocol):
    """Anything with .encode(list_of_texts) -> 2D array. Lets tests swap in a fake."""
    def encode(self, texts: List[str], **kwargs) -> np.ndarray: ...


def load_encoder(model_name: str = DEFAULT_MODEL) -> Encoder:
    # imported here so tests don't need to load torch
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)  # downloads once, then cached locally


# ------------------------------------------------------------------ BM25 ---

_stemmer = snowballstemmer.stemmer("english")   # standard Snowball (Porter2) stemmer


def words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def tokenize(text: str) -> List[str]:
    """Lowercase, drop filler words, reduce words to their stem (any English word)."""
    return _stemmer.stemWords([w for w in words(text) if w not in STOPWORDS and len(w) > 1])


class SpellFixer:
    """
    Fixes typos in a query using the document's OWN vocabulary.

    Works for any word: a query word that does not appear in the PDF is replaced
    by the most similar word that does (similarity >= cutoff). Words that are
    already in the PDF, short words and numbers are never changed.
    """

    def __init__(self, texts: List[str], cutoff: float = 0.85, min_len: int = 5):
        self.vocab = {w for t in texts for w in words(t) if len(w) >= 3 and not w.isdigit()}
        self.by_len: Dict[int, List[str]] = {}
        for w in self.vocab:
            self.by_len.setdefault(len(w), []).append(w)
        self.cutoff, self.min_len = cutoff, min_len

    def fix_word(self, word: str) -> str:
        low = word.lower()
        if (len(low) < self.min_len or low in self.vocab or low in STOPWORDS
                or not low.isalpha()):
            return word
        # a typo changes length by at most a couple of letters
        pool = [w for n in range(len(low) - 2, len(low) + 3) for w in self.by_len.get(n, [])]
        match = difflib.get_close_matches(low, pool, n=1, cutoff=self.cutoff)
        return match[0] if match else word

    def fix(self, query: str) -> str:
        return re.sub(r"[A-Za-z]+", lambda m: self.fix_word(m.group(0)), query)


class BM25:
    """Classic Okapi BM25 keyword ranking (no extra dependency)."""

    def __init__(self, texts: List[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lens) / len(self.lens)) or 1.0
        self.k1, self.b = k1, b
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs), dtype="float32")
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, doc in enumerate(self.docs):
                tf = doc.get(term, 0)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
                    out[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return out


# ------------------------------------------------------------- retriever ---

class Retriever:
    def __init__(self, encoder: Optional[Encoder] = None):
        self.encoder = encoder or load_encoder()
        self.index: Optional[faiss.Index] = None
        self.bm25: Optional[BM25] = None
        self.speller: Optional[SpellFixer] = None
        self.chunks: List[Chunk] = []

    # ---- embedding ------------------------------------------------------
    def _embed(self, texts: List[str]) -> np.ndarray:
        vecs = np.asarray(self.encoder.encode(texts, batch_size=32,
                                              show_progress_bar=False),
                          dtype="float32")
        faiss.normalize_L2(vecs)   # unit length -> inner product = cosine similarity
        return vecs

    # ---- build ----------------------------------------------------------
    def build(self, chunks: List[Chunk]) -> None:
        if not chunks:
            raise ValueError("No chunks to index.")
        useful = [c for c in chunks if len(c.text.split()) >= MIN_CHUNK_WORDS]
        chunks = useful or list(chunks)          # tiny PDF: keep everything
        vecs = self._embed([c.text for c in chunks])
        self.index = faiss.IndexFlatIP(vecs.shape[1])  # exact search; fine up to ~100k chunks
        self.index.add(vecs)
        self.chunks = list(chunks)
        self._build_keyword_side()

    def _build_keyword_side(self) -> None:
        texts = [c.text for c in self.chunks]
        self.bm25 = BM25(texts)
        self.speller = SpellFixer(texts)

    def _require_index(self):
        if self.index is None:
            raise RuntimeError("Index is empty. Call build() first.")

    def _cosine(self, qvec: np.ndarray, positions: List[int]) -> Dict[int, float]:
        vecs = np.vstack([self.index.reconstruct(int(p)) for p in positions])
        return {p: float(s) for p, s in zip(positions, vecs @ qvec[0])}

    # ---- search ---------------------------------------------------------
    def search(self, query: str, k: int = 4,
               min_score: float = 0.0) -> List[Tuple[Chunk, float]]:
        """
        Hybrid search. Returns up to k (chunk, cosine_score) pairs, best first.

        A chunk is kept if its meaning is close enough (cosine >= min_score)
        OR it contains the query's keywords (BM25 match). Ranking uses RRF.
        """
        self._require_index()
        if not query.strip():
            raise ValueError("Query is empty.")
        query = self.speller.fix(query)   # typos -> closest words in the PDF
        n = len(self.chunks)
        qvec = self._embed([query])

        # 1) meaning
        dense_scores, dense_ids = self.index.search(qvec, min(CANDIDATES, n))
        dense_rank = [int(i) for i in dense_ids[0] if i != -1]

        # 2) keywords
        kw = self.bm25.scores(query)
        kw_rank = [int(i) for i in np.argsort(-kw)[:CANDIDATES] if kw[i] > 0]

        # 3) fuse rankings
        fused: Dict[int, float] = {}
        for ranking in (dense_rank, kw_rank):
            for rank, pos in enumerate(ranking):
                fused[pos] = fused.get(pos, 0.0) + 1.0 / (RRF_K + rank + 1)

        cos = self._cosine(qvec, list(fused))
        keyword_hits = set(kw_rank)
        keep = [p for p in fused if cos[p] >= min_score or p in keyword_hits]
        keep.sort(key=lambda p: -fused[p])
        return [(self.chunks[p], cos[p]) for p in keep[:k]]

    def with_neighbors(self, query: str, hits: List[Tuple[Chunk, float]],
                       top_n: int = 2, window: int = 1) -> List[Tuple[Chunk, float]]:
        """Add chunks from pages next to the top_n hits (topics that continue on the next slide)."""
        if not hits:
            return hits
        have = {c.chunk_id for c, _ in hits}
        pages = {c.page + d for c, _ in hits[:top_n] for d in range(-window, window + 1)}
        extra = [i for i, c in enumerate(self.chunks)
                 if c.page in pages and c.chunk_id not in have]
        if not extra:
            return hits
        cos = self._cosine(self._embed([query]), extra)
        return hits + [(self.chunks[i], cos[i]) for i in extra]

    # ---- persistence (so a big PDF isn't re-embedded every run) ----------
    def save(self, folder: str) -> None:
        self._require_index()
        os.makedirs(folder, exist_ok=True)
        faiss.write_index(self.index, os.path.join(folder, "index.faiss"))
        with open(os.path.join(folder, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in self.chunks], f, ensure_ascii=False)

    def load(self, folder: str) -> None:
        self.index = faiss.read_index(os.path.join(folder, "index.faiss"))
        with open(os.path.join(folder, "chunks.json"), encoding="utf-8") as f:
            self.chunks = [Chunk(**c) for c in json.load(f)]
        if self.index.ntotal != len(self.chunks):
            raise ValueError("Index and chunks are out of sync; rebuild the index.")
        self._build_keyword_side()   # cheap, so rebuilt on load


if __name__ == "__main__":
    # python -m app.retriever my.pdf "your question"
    import sys
    from app.ingestion.ingest import ingest

    pdf, question = sys.argv[1], sys.argv[2]
    r = Retriever()
    r.build(ingest(pdf))
    print(f"Indexed {len(r.chunks)} chunks.\n")
    for chunk, score in r.search(question, k=4):
        print(f"[page {chunk.page} | score {score:.3f}]")
        print(chunk.text[:300], "...\n")
