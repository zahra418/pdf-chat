"""
Reranker: a cross-encoder that reads (question, chunk) TOGETHER and scores
how well the chunk answers the question.

Why: the first search (embeddings + keywords) is fast but shallow. It can rank
a chunk high just because it shares a word with the question. A cross-encoder
is slower but much more precise, so we use it on the ~20 candidates only.

Scores are probabilities from 0 (irrelevant) to 1 (answers the question).
"""

import math
import os
from typing import List, Protocol

RERANK_MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")


class Reranker(Protocol):
    def score(self, query: str, texts: List[str]) -> List[float]: ...


def _to_probabilities(values: List[float]) -> List[float]:
    """Some library versions return raw logits, others probabilities. Normalise to 0..1."""
    if all(0.0 <= v <= 1.0 for v in values):
        return values
    return [1.0 / (1.0 + math.exp(-v)) for v in values]


class CrossEncoderReranker:
    def __init__(self, model_name: str = RERANK_MODEL):
        from sentence_transformers import CrossEncoder   # lazy: tests don't need torch
        self.model = CrossEncoder(model_name)             # ~90 MB, downloaded once

    def score(self, query: str, texts: List[str]) -> List[float]:
        if not texts:
            return []
        raw = self.model.predict([(query, t) for t in texts], show_progress_bar=False)
        return _to_probabilities([float(v) for v in raw])


def load_reranker(model_name: str = RERANK_MODEL):
    """Return a reranker, or None if it can't be loaded (the app then works without it)."""
    try:
        return CrossEncoderReranker(model_name)
    except Exception as e:   # no internet on first run, missing library, ...
        print(f"[reranker] disabled: {e}")
        return None
