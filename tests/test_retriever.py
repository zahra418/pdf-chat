"""
Retriever tests use a tiny fake encoder (bag-of-words hashing) so they run
in milliseconds with no model download. The real MiniLM model is only
needed when you run the app.
"""

import re
import zlib

import numpy as np
import pytest

from app.ingestion.ingest import Chunk
from app.retrieval.retriever import Retriever


class FakeEncoder:
    dim = 256

    def encode(self, texts, **kwargs):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                out[row, zlib.crc32(word.encode()) % self.dim] += 1.0
        return out


CHUNKS = [
    Chunk("Photosynthesis lets plants turn sunlight into energy.", page=1, chunk_id=0),
    Chunk("The French Revolution began in 1789 in Paris.", page=2, chunk_id=1),
    Chunk("Neural networks learn weights using gradient descent.", page=3, chunk_id=2),
    Chunk("Plants need water and sunlight to grow.", page=4, chunk_id=3),
]


@pytest.fixture
def retriever():
    r = Retriever(encoder=FakeEncoder())
    r.build(CHUNKS)
    return r


def test_finds_most_relevant_chunk(retriever):
    top_chunk, score = retriever.search("how do neural networks learn weights", k=1)[0]
    assert top_chunk.page == 3
    assert 0 < score <= 1.0001


def test_best_results_first(retriever):
    results = retriever.search("plants sunlight", k=4)
    assert {results[0][0].page, results[1][0].page} == {1, 4}


def test_k_larger_than_index(retriever):
    assert len(retriever.search("plants", k=50)) == len(CHUNKS)


def test_min_score_filters_irrelevant(retriever):
    assert retriever.search("zebra xylophone", k=4, min_score=0.1) == []


def test_save_and_load_roundtrip(retriever, tmp_path):
    retriever.save(tmp_path)
    fresh = Retriever(encoder=FakeEncoder())
    fresh.load(tmp_path)
    assert fresh.search("French Revolution Paris", k=1)[0][0].page == 2


def test_errors():
    r = Retriever(encoder=FakeEncoder())
    with pytest.raises(RuntimeError):
        r.search("anything")
    with pytest.raises(ValueError):
        r.build([])
    r.build(CHUNKS)
    with pytest.raises(ValueError):
        r.search("   ")


# ---- hybrid search, filtering, neighbors ------------------------------------

from app.retrieval.retriever import BM25, SpellFixer, tokenize


@pytest.mark.parametrize("a,b", [("running", "runs"), ("copies", "copy"),
                                 ("governments", "government"), ("developed", "developing"),
                                 ("studies", "study")])
def test_stemmer_matches_word_forms(a, b):
    assert tokenize(a) == tokenize(b)


def test_tokenize_drops_filler():
    assert tokenize("What is this according to the PDF") == []


DOC = ["Photosynthesis converts sunlight into chemical energy inside chloroplasts.",
       "Software engineers protect intellectual property and confidentiality.",
       "The government introduced new environmental regulations."]


@pytest.mark.parametrize("typo,fixed", [
    ("photosyntesis", "photosynthesis"), ("chloroplats", "chloroplasts"),
    ("goverment", "government"), ("enviromental", "environmental"),
    ("confidentialty", "confidentiality"), ("inteleectual", "intellectual"),
    ("regulatons", "regulations"), ("enginers", "engineers"),
])
def test_spellfixer_fixes_any_word_from_the_document(typo, fixed):
    assert SpellFixer(DOC).fix(f"what about {typo}?") == f"what about {fixed}?"


def test_spellfixer_leaves_correct_and_unknown_words_alone():
    fixer = SpellFixer(DOC)
    assert fixer.fix("sunlight energy") == "sunlight energy"          # already correct
    assert fixer.fix("zebra xylophone 2024") == "zebra xylophone 2024"  # nothing similar
    assert fixer.fix("the cat") == "the cat"                            # short words untouched


def test_search_survives_typos():
    r = Retriever(encoder=BlindEncoder())     # meaningless embeddings: keywords only
    r.build(CHUNKS)
    assert r.search("revolutoin", k=1, min_score=1.5)[0][0].page == 2
    assert r.search("photosynthsis", k=1, min_score=1.5)[0][0].page == 1


def test_bm25_prefers_exact_keyword():
    bm = BM25(["the ACM code of ethics", "software is fun", "ethics in general"])
    scores = bm.scores("ACM")
    assert scores.argmax() == 0 and scores[1] == 0


class BlindEncoder:
    """Embeddings that carry no meaning at all: only BM25 can find anything."""
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 8), dtype="float32")


def test_keyword_match_survives_low_cosine():
    r = Retriever(encoder=BlindEncoder())
    r.build(CHUNKS)
    top = r.search("revolution", k=1, min_score=1.5)   # cosine can never reach 1.5
    assert top and top[0][0].page == 2


def test_tiny_title_chunks_are_skipped():
    chunks = CHUNKS + [Chunk("Chapter 1- Introduction Lecture 2", page=9, chunk_id=9)]
    r = Retriever(encoder=FakeEncoder())
    r.build(chunks)
    assert 9 not in {c.page for c in r.chunks}


def test_tiny_pdf_keeps_everything():
    r = Retriever(encoder=FakeEncoder())
    r.build([Chunk("Short slide", page=1, chunk_id=0)])
    assert len(r.chunks) == 1


def test_with_neighbors_adds_next_page():
    slides = [
        Chunk("Issues of professional responsibility part one confidentiality competence", 26, 0),
        Chunk("Issues of professional responsibility part two intellectual property misuse", 27, 1),
        Chunk("Completely unrelated slide about weather stations and sensors", 40, 2),
    ]
    r = Retriever(encoder=FakeEncoder())
    r.build(slides)
    hits = [(slides[0], 0.9)]
    pages = [c.page for c, _ in r.with_neighbors("confidentiality", hits)]
    assert pages[0] == 26 and 27 in pages and 40 not in pages