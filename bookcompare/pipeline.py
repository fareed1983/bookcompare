"""Comparing two books from start to finish.

compare_pair() is used both by notebook 03 (all pairs, in a loop) and by
the app (one pair, when the user asks for it). It works with any "store"
object that has the methods of db.Neo4jStore, which is how the tests run it
without a database.
"""

import time
from dataclasses import dataclass

from . import overlap
from .measures import DirectionSummary, pair_summary, summarize_direction


@dataclass
class PairResult:
    summary: dict
    passages_ab: list[dict]
    passages_ba: list[dict]
    chapters_ab: list[dict]
    chapters_ba: list[dict]
    dir_ab: DirectionSummary
    dir_ba: DirectionSummary
    seconds: float


class BookCache:
    """Keeps passages, chapters and word runs of books already read."""

    def __init__(self, store):
        self.store = store
        self._passages, self._chapters, self._shingles = {}, {}, {}

    def passages(self, book_id):
        if book_id not in self._passages:
            self._passages[book_id] = self.store.passages(book_id)
        return self._passages[book_id]

    def chapters(self, book_id):
        if book_id not in self._chapters:
            self._chapters[book_id] = self.store.chapters(book_id)
        return self._chapters[book_id]

    def shingles(self, book_id):
        if book_id not in self._shingles:
            self._shingles[book_id] = overlap.book_shingles(self.store.book_texts(book_id))
        return self._shingles[book_id]

# Match in book b for every passage of book a & word share
def _passage_direction(store, cache, a, b) -> list[dict]:
    passages = cache.passages(a)
    hits = store.search("psg", [p["node_id"] for p in passages], b)
    text_of = {p["node_id"]: p["text"] for p in passages}
    other = cache.shingles(b)
    return [{"src": h["src"], "dst": h["dst"], "cosine": h["cosine"],
             "share": overlap.word_share(text_of[h["src"]], other)} for h in hits]

# Chapter match in book b for every chapter of book a
def _chapter_direction(store, cache, a, b) -> list[dict]:
    chapters_a = cache.chapters(a)
    pos_b = {c["node_id"]: c["position"] for c in cache.chapters(b)}
    pos_a = {c["node_id"]: c["position"] for c in chapters_a}
    hits = store.search("chap", [c["node_id"] for c in chapters_a], b)
    return [{"src": h["src"], "dst": h["dst"], "cosine": h["cosine"],
             "pos_a": pos_a[h["src"]], "pos_b": pos_b.get(h["dst"], -1)} for h in hits]

# Compare books a and b in both directions and optionally store the result
def compare_pair(store, a: int, b: int, cache: BookCache | None = None,
                 save: bool = True) -> PairResult:
    start = time.time()
    cache = cache or BookCache(store)
    passages_ab = _passage_direction(store, cache, a, b)
    passages_ba = _passage_direction(store, cache, b, a)
    chapters_ab = _chapter_direction(store, cache, a, b)
    chapters_ba = _chapter_direction(store, cache, b, a)
    dir_ab, dir_ba = summarize_direction(passages_ab), summarize_direction(passages_ba)
    lo, hi = min(a, b), max(a, b)
    if (lo, hi) == (a, b):
        summary = pair_summary(a, b, store.root_cosine(a, b), dir_ab, dir_ba, chapters_ab, chapters_ba)
    else:  # always summarize from the lower id so the stored row has a fixed direction
        summary = pair_summary(b, a, store.root_cosine(a, b), dir_ba, dir_ab, chapters_ba, chapters_ab)
    if save:
        store.save_matches(a, b, passages_ab, chapters_ab)
        store.save_matches(b, a, passages_ba, chapters_ba)
        store.save_pair(summary)
    seconds = time.time() - start
    summary["seconds"] = round(seconds, 2)
    return PairResult(summary, passages_ab, passages_ba, chapters_ab, chapters_ba,
                      dir_ab, dir_ba, seconds)
