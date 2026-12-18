"""
Citation checking: does each cited line really come from the page it cites?

LLMs often put a correct fact next to the wrong page number. We check every
line that has a citation against the text of the source pages:

  support(pages) = share of the line's words found on those pages,
                   weighted by IDF so rare words ("intellectual", "copyright")
                   count much more than common ones ("software", "should").

  * cited pages explain most of the line    -> keep (trust the model)
  * cited pages are weak AND another page is
    clearly better                          -> replace the citation
  * no page supports it                     -> flag as unsupported

Works on any document: it only uses the words of the pages themselves.
"""

import re
from typing import Dict, Iterable, List, Set, Tuple

from app.retrieval.retriever import tokenize

MIN_SUPPORT = 0.5   # below this, no page backs the line -> unsupported
KEEP_SUPPORT = 0.6  # cited pages explaining >= 60% of the line's key words are trusted
MARGIN = 0.2        # a replacement must be at least this much better than the cited pages
MAX_PAGES = 3       # at most this many pages in a corrected citation
MIN_GAIN = 0.15     # a page is only added to a citation if it explains this much more

# [p. 3] [p. 3, 5] [p. 3, p. 5] [pp. 3-5] [page 3] [Source - page 3]
CITATION = re.compile(r"\s*\[(?:source\s*[-:]\s*)?(?:p\.?|pages?|pp\.?|slides?|sections?)\s*(\d[^\]]*)\]", re.I)


def pages_in(citation_body: str) -> Set[int]:
    pages = set()
    for a, b in re.findall(r"(\d+)\s*[-–]\s*(\d+)", citation_body):
        a, b = int(a), int(b)
        if 0 < b - a <= 50:
            pages.update(range(a, b + 1))
    pages.update(int(n) for n in re.findall(r"\d+", citation_body))
    return pages


def format_citation(pages: Iterable[int]) -> str:
    return "[p. " + ", ".join(str(p) for p in sorted(pages)) + "]"


class CitationChecker:
    def __init__(self, page_texts: Dict[int, str], idf: Dict[str, float]):
        self.page_tokens = {p: set(tokenize(t)) for p, t in page_texts.items()}
        self.idf = idf
        known = sorted(idf.values())
        self.default_idf = known[len(known) // 2] if known else 1.0  # median for unseen words

    def _weight(self, token: str) -> float:
        return self.idf.get(token, self.default_idf)

    def support(self, tokens: Set[str], pages: Iterable[int]) -> float:
        total = sum(self._weight(t) for t in tokens)
        if not total:
            return 0.0
        covered = set().union(*(self.page_tokens.get(p, set()) for p in pages)) if pages else set()
        return sum(self._weight(t) for t in tokens if t in covered) / total

    def best_pages(self, tokens: Set[str]) -> Tuple[List[int], float]:
        """Greedy: pick the pages that together explain the line best."""
        chosen: List[int] = []
        score = 0.0
        while len(chosen) < MAX_PAGES:
            options = [(self.support(tokens, chosen + [p]), -p, p)
                       for p in self.page_tokens if p not in chosen]
            if not options:
                break
            new_score, _, page = max(options)
            if chosen and new_score - score < MIN_GAIN:
                break
            chosen.append(page)
            score = new_score
        return chosen, score

    def check(self, text: str) -> Tuple[str, List[str], List[str]]:
        """Return (corrected_text, corrections, unsupported_lines)."""
        corrections, unsupported, out_lines = [], [], []
        for line in text.split("\n"):
            cites = list(CITATION.finditer(line))
            if not cites:
                out_lines.append(line)
                continue
            content = CITATION.sub("", line)
            tokens = set(tokenize(content))
            if len(tokens) < 2:            # too short to judge
                out_lines.append(line)
                continue

            cited = set().union(*(pages_in(m.group(1)) for m in cites))
            cited_score = self.support(tokens, cited)
            best, best_score = self.best_pages(tokens)

            if best_score < MIN_SUPPORT:
                unsupported.append(content.strip(" -*•"))
                out_lines.append(line)
            elif cited_score >= KEEP_SUPPORT or best_score - cited_score <= MARGIN:
                out_lines.append(line)
            else:
                new = format_citation(best)
                corrections.append(f"{format_citation(cited)} -> {new}: "
                                   f"{content.strip(' -*•')[:60]}")
                # put one corrected citation where the first old one was
                first = cites[0]
                line = line[:first.start()] + " " + new + CITATION.sub("", line[first.end():])
                out_lines.append(line)
        return "\n".join(out_lines), corrections, unsupported


def checker_for(chunks, idf: Dict[str, float]) -> CitationChecker:
    pages: Dict[int, List[str]] = {}
    for c in chunks:
        pages.setdefault(c.page, []).append(c.text)
    return CitationChecker({p: " ".join(t) for p, t in pages.items()}, idf)
