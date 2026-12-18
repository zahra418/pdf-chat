"""Citation checker tests: generic text, no model needed."""

from app.generation.citations import CitationChecker, pages_in
from app.retrieval.retriever import BM25

PAGES = {
    1: "Photosynthesis lets plants turn sunlight into chemical energy in chloroplasts.",
    2: "The French Revolution began in 1789 when citizens stormed the Bastille in Paris.",
    3: "Neural networks learn their weights with gradient descent and backpropagation.",
    4: "Plants also need water, minerals and carbon dioxide to grow.",
}


def checker():
    return CitationChecker(PAGES, BM25(list(PAGES.values())).idf)


def test_pages_in_formats():
    assert pages_in("3") == {3}
    assert pages_in("3, 5") == {3, 5}
    assert pages_in("3, p. 5") == {3, 5}
    assert pages_in("8-10") == {8, 9, 10}


def test_correct_citation_is_kept():
    text = "- The Revolution began in 1789 in Paris [p. 2]"
    fixed, corrections, unsupported = checker().check(text)
    assert fixed == text and corrections == [] and unsupported == []


def test_wrong_citation_is_replaced():
    fixed, corrections, _ = checker().check("- Networks learn weights by gradient descent [p. 1]")
    assert fixed == "- Networks learn weights by gradient descent [p. 3]"
    assert len(corrections) == 1


def test_fact_spread_over_two_pages_cites_both():
    fixed, _, _ = checker().check("- Plants use chloroplasts and need minerals and water [p. 2]")
    assert fixed.endswith("[p. 1, 4]")


def test_made_up_fact_is_flagged_not_changed():
    text = "- Quantum computers break encryption easily [p. 1]"
    fixed, corrections, unsupported = checker().check(text)
    assert fixed == text and corrections == [] and len(unsupported) == 1


def test_lines_without_citations_are_untouched():
    text = "Here is what the document says:\n\nSome intro line"
    assert checker().check(text)[0] == text
