# Measurements shown by this tool

from dataclasses import dataclass, field

import numpy as np

from . import config

# Passage categories shown in the app
COPIED = "copied"                # meaning and words matches
PARTLY_REWORDED = "partly reworded"
REWORDED = "reworded"            # meaning match but very few words
SHORT = "twin, too short to check words"
COPIED_LOW_COSINE = "copied, below twin threshold"
NO_MATCH = "no match"

CATEGORY_ORDER = [COPIED, PARTLY_REWORDED, REWORDED, SHORT, COPIED_LOW_COSINE, NO_MATCH]

# Convert back to cos as Neo4j cos indexes return (1 + cos) / 2
def score_to_cosine(score: float) -> float:
    return 2.0 * float(score) - 1.0

# Put one passage into a category based on best-match cosine and word share
def passage_category(cosine: float, share: float | None) -> str:
    twin = cosine >= config.TWIN_COSINE
    if twin:
        if share is None:
            return SHORT
        if share >= config.COPY_SHARE:
            return COPIED
        if share < config.REWORDED_MAX_SHARE:
            return REWORDED
        return PARTLY_REWORDED
    if share is not None and share >= config.COPY_SHARE:
        return COPIED_LOW_COSINE
    return NO_MATCH


# Results of search from book A to book B (one direction)
@dataclass
class DirectionSummary:
    n_passages: int
    chamfer: float            # mean of best-match cosine
    twin_rate: float          # rate of passages with a twin
    copy_rate: float          # rate of passages (with >= 5 words) that are copied
    n_twins: int
    n_copied: int
    n_reworded: int           # twins but words mostly do not match
    categories: dict = field(default_factory=dict)

# rows: one dict for each passage of A with keys 'cosine' and 'share'
def summarize_direction(rows: list[dict]) -> DirectionSummary:
    if not rows:
        return DirectionSummary(0, float("nan"), float("nan"), float("nan"), 0, 0, 0, {})
    cos = np.array([r["cosine"] for r in rows], dtype=float)
    shares = [r["share"] for r in rows if r["share"] is not None]
    cats = [passage_category(r["cosine"], r["share"]) for r in rows]
    counts = {c: cats.count(c) for c in CATEGORY_ORDER}
    n_copied_words = sum(1 for s in shares if s >= config.COPY_SHARE)
    return DirectionSummary(
        n_passages=len(rows),
        chamfer=float(cos.mean()),
        twin_rate=float((cos >= config.TWIN_COSINE).mean()),
        copy_rate=(n_copied_words / len(shares)) if shares else float("nan"),
        n_twins=int((cos >= config.TWIN_COSINE).sum()),
        n_copied=counts[COPIED],
        n_reworded=counts[REWORDED],
        categories=counts,
    )

# Spearman rank correlation with average ranks for ties
def spearman(x, y) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return float("nan")

    def ranks(v):
        order = v.argsort(kind="mergesort")
        r = np.empty(len(v))
        r[order] = np.arange(1, len(v) + 1)
        for val in np.unique(v):           # average ranks of ties
            idx = v == val
            r[idx] = r[idx].mean()
        return r

    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])

# Do matched chapters appear in the same order in both books?  Spearman correlation returned
def chapter_order(matches: list[dict]) -> float:
    good = [m for m in matches if m["cosine"] >= config.CHAPTER_MATCH_COSINE]
    if len(good) < 3:
        return float("nan")
    return spearman([m["pos_a"] for m in good], [m["pos_b"] for m in good])


def mean_of_two(a: float, b: float) -> float:
    vals = [v for v in (a, b) if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


@dataclass
class Verdict:
    label: str
    explanation: str

# Plain-language judgement from the pair twin rate (mean of both directions)
def verdict(twin_rate: float) -> Verdict:
    if np.isnan(twin_rate):
        return Verdict("Not compared", "No passages were available for this pair.")
    pct = f"{twin_rate:.0%}"
    if twin_rate >= config.VERDICT_EDITION:
        return Verdict(
            "Very high overlap: likely another edition or version",
            f"About {pct} of passages have a near-identical passage in the other book.",
        )
    if twin_rate >= config.VERDICT_SHARED:
        return Verdict(
            "Substantial shared material: likely an adaptation or partial reuse",
            f"About {pct} of passages have a near-identical passage in the other book. "
            "Check the chapter map to see which parts are shared.",
        )
    return Verdict(
        "No substantial shared material",
        f"Only {pct} of passages have a near-identical passage in the other book. "
        "The books may still be on the same subject; see topic similarity.",
    )

# One row per pair of books with average over both directions
def pair_summary(a: int, b: int, root_cosine: float,
                 ab: DirectionSummary, ba: DirectionSummary,
                 chap_ab: list[dict], chap_ba: list[dict]) -> dict:
    chap_cos_ab = [m["cosine"] for m in chap_ab]
    chap_cos_ba = [m["cosine"] for m in chap_ba]
    twin = mean_of_two(ab.twin_rate, ba.twin_rate)
    v = verdict(twin)
    return {
        "a": int(a),
        "b": int(b),
        "root_cos": float(root_cosine),
        "chapter_chamfer": mean_of_two(float(np.mean(chap_cos_ab)) if chap_cos_ab else float("nan"),
                                       float(np.mean(chap_cos_ba)) if chap_cos_ba else float("nan")),
        "chapter_order": mean_of_two(chapter_order(chap_ab), chapter_order(chap_ba)),
        "leaf_chamfer": mean_of_two(ab.chamfer, ba.chamfer),
        "twin_rate": twin,
        "twin_rate_ab": ab.twin_rate,
        "twin_rate_ba": ba.twin_rate,
        "copy_rate": mean_of_two(ab.copy_rate, ba.copy_rate),
        "n_passages_a": ab.n_passages,
        "n_passages_b": ba.n_passages,
        "n_twins_ab": ab.n_twins,
        "n_twins_ba": ba.n_twins,
        "n_copied_ab": ab.n_copied,
        "n_copied_ba": ba.n_copied,
        "n_reworded_ab": ab.n_reworded,
        "n_reworded_ba": ba.n_reworded,
        "verdict": v.label,
    }
