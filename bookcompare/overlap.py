# "shingle" is a run of five consecutive words within one node

import re
from typing import Iterable

from . import config

_WORD = re.compile(r"\w+")


# Text lower-case & split it into words
def words(text: str | None) -> list[str]:
    return _WORD.findall((text or "").lower())

# All runs of k consecutive words in text
def shingles(text: str | None, k: int = config.SHINGLE_WORDS) -> set[str]:
    w = words(text)
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}

# Union of the shingles of each book node
def book_shingles(texts: Iterable[str | None], k: int = config.SHINGLE_WORDS) -> set[str]:
    found: set[str] = set()
    for t in texts:
        found |= shingles(t, k)
    return found

# Share of the text's shingles that occur anywhere in the other book min k words
def word_share(passage_text: str | None, other_book: set[str],
               k: int = config.SHINGLE_WORDS) -> float | None:

    s = shingles(passage_text, k)
    if not s:
        return None
    return len(s & other_book) / len(s)
