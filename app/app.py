"""BookCompare: a small web app for finding shared material between textbooks.

Run in project folder: streamlit run app/app.py

It reads the comparisons stored in Neo4j by notebook 03. A pair that has
not been compared yet can be compared from the app. The vector searches uses
index in Neo4j and the result is stored for next time.
"""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from bookcompare import config, measures  # noqa: E402
from bookcompare.db import Neo4jStore  # noqa: E402
from bookcompare.pipeline import compare_pair  # noqa: E402

st.set_page_config(page_title="BookCompare", page_icon="📚", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_resource
def get_store():
    return Neo4jStore()


@st.cache_data(ttl=600)
def load_books() -> pd.DataFrame:
    return pd.DataFrame(get_store().books())


@st.cache_data(ttl=600)
def load_pairs() -> pd.DataFrame:
    rows = get_store().read_pairs()
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["a", "b", "root_cos", "twin_rate"])


@st.cache_data(ttl=600)
def load_chapter_map(a: int, b: int) -> pd.DataFrame:
    return pd.DataFrame(get_store().read_chapter_map(a, b))


@st.cache_data(ttl=600)
def load_passages(a: int, b: int) -> pd.DataFrame:
    return pd.DataFrame(get_store().read_passages(a, b))


def refresh():
    load_pairs.clear()
    load_chapter_map.clear()
    load_passages.clear()


def pct(value) -> str:
    return "–" if value is None or value != value else f"{value:.0%}"


def num(value, digits=3) -> str:
    return "–" if value is None or value != value else f"{value:.{digits}f}"


def short(text, n=160):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


try:
    books = load_books()
except Exception as exc:  # most often Neo4j is not running or .env is missing
    st.error(f"Could not connect to Neo4j at {config.NEO4J_URI}: {exc}")
    st.stop()

title_of = dict(zip(books.book_id, books.title))
book_ids = list(books.book_id)


def label(book_id: int) -> str:
    return f"{book_id} · {title_of.get(book_id, '?')}"


# layout
st.sidebar.title("📚 BookCompare")
page = st.sidebar.radio("Page", ["Compare two books", "Find related books", "Library overview", "About"])
pairs = load_pairs()
st.sidebar.caption(f"{len(books)} books in the library · {len(pairs)} pairs compared")


def verdict_box(twin_rate):
    twin_rate = float("nan") if twin_rate is None else float(twin_rate)
    v = measures.verdict(twin_rate)
    if twin_rate >= config.VERDICT_EDITION:
        st.error(f"**{v.label}**  \n{v.explanation}")
    elif twin_rate >= config.VERDICT_SHARED:
        st.warning(f"**{v.label}**  \n{v.explanation}")
    else:
        st.success(f"**{v.label}**  \n{v.explanation}")


def topic_rank(root_cos: float) -> str:
    if pairs.empty or "root_cos" not in pairs:
        return ""
    rank = int((pairs.root_cos > root_cos + 1e-12).sum()) + 1
    return f"rank {rank} of {len(pairs)} pairs"


# compare
if page == "Compare two books":
    st.header("Compare two books")
    c1, c2 = st.columns(2)
    with c1:
        a = st.selectbox("Book A", book_ids, format_func=label, index=0)
    with c2:
        b = st.selectbox("Book B", book_ids, format_func=label, index=min(1, len(book_ids) - 1))
    if a == b:
        st.info("Choose two different books.")
        st.stop()

    pair = get_store().read_pair(a, b)
    if pair is None:
        st.info("This pair has not been compared yet. Comparing runs the vector searches in "
                "Neo4j and usually takes under a minute.")
        if st.button("Compare now", type="primary"):
            with st.spinner("Searching passages and chapters in Neo4j…"):
                start = time.time()
                compare_pair(get_store(), a, b, save=True)
                st.session_state["last_compare_seconds"] = time.time() - start
            refresh()
            st.rerun()
        st.stop()

    if "last_compare_seconds" in st.session_state:
        st.caption(f"Compared in {st.session_state.pop('last_compare_seconds'):.1f} s")

    verdict_box(pair["twin_rate"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Topic similarity (root cosine)", num(pair["root_cos"]), topic_rank(pair["root_cos"]),
              delta_color="off")
    m2.metric("Passages of A with a twin in B", pct(pair.get("twin_rate_ab")),
              f"{pair.get('n_twins_ab', 0)} of {pair.get('n_passages_a', 0)}", delta_color="off")
    m3.metric("Passages of B with a twin in A", pct(pair.get("twin_rate_ba")),
              f"{pair.get('n_twins_ba', 0)} of {pair.get('n_passages_b', 0)}", delta_color="off")
    m4.metric("Copied word for word", pct(pair.get("copy_rate")),
              f"{(pair.get('n_reworded_ab') or 0) + (pair.get('n_reworded_ba') or 0)} reworded twins",
              delta_color="off")

    direction = st.radio("Direction", [f"A → B", f"B → A"], horizontal=True)
    src, dst = (a, b) if direction.startswith("A") else (b, a)
    tab_map, tab_psg, tab_details = st.tabs(["Chapter map", "Shared passages", "Details"])

    with tab_map:
        cm = load_chapter_map(src, dst)
        if cm.empty:
            st.write("No chapters stored for this pair.")
        else:
            cm = cm.assign(matched=cm.cosine >= config.CHAPTER_MATCH_COSINE)
            st.caption(f"Each chapter of {label(src)} with its closest chapter in {label(dst)}. "
                       f"Matched means cosine ≥ {config.CHAPTER_MATCH_COSINE:.2f}.")
            st.dataframe(
                cm[["pos_a", "src_title", "pos_b", "dst_title", "cosine", "matched"]],
                column_config={
                    "pos_a": st.column_config.NumberColumn("#", width="small"),
                    "src_title": st.column_config.TextColumn("Chapter in this book"),
                    "pos_b": st.column_config.NumberColumn("#", width="small"),
                    "dst_title": st.column_config.TextColumn("Closest chapter in the other book"),
                    "cosine": st.column_config.ProgressColumn("Cosine", min_value=0.0, max_value=1.0,
                                                              format="%.2f"),
                    "matched": st.column_config.CheckboxColumn("Matched"),
                },
                hide_index=True, width="stretch",
            )
            order = measures.chapter_order(cm.to_dict("records"))
            if order == order:  # not NaN
                st.caption(f"Chapter order agreement (Spearman, matched chapters only): {order:.2f}")

    with tab_psg:
        ps = load_passages(src, dst)
        if ps.empty:
            st.write("No passages stored for this pair.")
        else:
            ps["share"] = ps["share"].astype(float)
            ps["category"] = [measures.passage_category(c, None if pd.isna(s) else s)
                              for c, s in zip(ps.cosine, ps.share)]
            counts = ps.category.value_counts().reindex(measures.CATEGORY_ORDER, fill_value=0)
            st.caption("Passages of this book by what was found in the other book: "
                       + " · ".join(f"{k}: {v}" for k, v in counts.items()))
            show = st.multiselect("Show", measures.CATEGORY_ORDER,
                                  default=[measures.COPIED, measures.PARTLY_REWORDED, measures.REWORDED])
            view = ps[ps.category.isin(show)].sort_values("cosine", ascending=False).reset_index(drop=True)
            st.dataframe(
                pd.DataFrame({
                    "category": view.category,
                    "cosine": view.cosine.round(3),
                    "words found": view.share.round(2),
                    "chapter": view.src_chapter,
                    "passage": view.src_text.map(short),
                    "other chapter": view.dst_chapter,
                    "matching passage": view.dst_text.map(short),
                }),
                hide_index=True, width="stretch", height=420,
            )
            st.download_button("Download all passages (CSV)", ps.to_csv(index=False).encode("utf-8"),
                               file_name=f"passages_{src}_to_{dst}.csv", mime="text/csv")
            if not view.empty:
                i = st.number_input("Show passage number", min_value=0, max_value=len(view) - 1, value=0)
                row = view.iloc[int(i)]
                left, right = st.columns(2)
                with left:
                    st.markdown(f"**{label(src)}** — {row.src_chapter}")
                    st.write(row.src_text)
                with right:
                    st.markdown(f"**{label(dst)}** — {row.dst_chapter}")
                    st.write(row.dst_text)
                st.caption(f"{row.category} · cosine {row.cosine:.3f} · "
                           f"{'' if pd.isna(row.share) else f'{row.share:.0%} of word runs found'}")

    with tab_details:
        st.dataframe(pd.Series(pair, name="value").astype(str).to_frame(), width="stretch")
        if st.button("Compare again"):
            with st.spinner("Recomputing…"):
                start = time.time()
                compare_pair(get_store(), a, b, save=True)
                st.session_state["last_compare_seconds"] = time.time() - start
            refresh()
            st.rerun()

# related books
elif page == "Find related books":
    st.header("Find related books")
    a = st.selectbox("Book", book_ids, format_func=label)
    if pairs.empty:
        st.info("No pairs have been compared yet. Run notebook 03 or compare pairs one by one.")
        st.stop()
    mine = pairs[(pairs.a == a) | (pairs.b == a)].copy()
    mine["other"] = [b if x == a else x for x, b in zip(mine.a, mine.b)]
    mine["twin_from_this_book"] = [r.twin_rate_ab if r.a == a else r.twin_rate_ba for r in mine.itertuples()]
    mine["book"] = mine.other.map(label)
    mine = mine.sort_values(["twin_rate", "root_cos"], ascending=False)
    st.caption("Books sharing material come first; the rest are ordered by topic similarity.")
    st.dataframe(
        mine[["book", "verdict", "twin_rate", "twin_from_this_book", "copy_rate", "root_cos"]],
        column_config={
            "book": "Other book", "verdict": "Verdict",
            "twin_rate": st.column_config.NumberColumn("Twin rate", format="%.3f"),
            "twin_from_this_book": st.column_config.NumberColumn("Share of this book with a twin", format="%.3f"),
            "copy_rate": st.column_config.NumberColumn("Copy rate", format="%.3f"),
            "root_cos": st.column_config.ProgressColumn("Topic similarity", min_value=0.0, max_value=1.0,
                                                        format="%.3f"),
        },
        hide_index=True, width="stretch",
    )

# library overview
elif page == "Library overview":
    st.header("Library overview")
    if pairs.empty:
        st.info("No pairs have been compared yet. Run notebook 03.")
        st.stop()
    measure = st.radio("Color by", ["twin_rate", "root_cos", "copy_rate"], horizontal=True,
                       format_func={"twin_rate": "Twin rate", "root_cos": "Topic similarity",
                                    "copy_rate": "Copy rate"}.get)
    grid = pd.DataFrame(index=book_ids, columns=book_ids, dtype=float)
    for r in pairs.itertuples():
        grid.loc[r.a, r.b] = grid.loc[r.b, r.a] = getattr(r, measure)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(grid.values.astype(float), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(book_ids)), book_ids)
    ax.set_yticks(range(len(book_ids)), [label(i)[:40] for i in book_ids], fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    st.pyplot(fig)
    st.subheader("Pairs with shared material")
    flagged = pairs[pairs.twin_rate >= config.VERDICT_SHARED].sort_values("twin_rate", ascending=False)
    st.dataframe(
        flagged.assign(book_a=flagged.a.map(label), book_b=flagged.b.map(label))[
            ["book_a", "book_b", "twin_rate", "copy_rate", "root_cos", "verdict"]],
        hide_index=True, width="stretch",
    )
    st.write(pairs.verdict.value_counts().rename("pairs"))
    st.download_button("Download all pair results (CSV)", pairs.to_csv(index=False).encode("utf-8"),
                       file_name="library_pair_results.csv", mime="text/csv")

# about
else:
    st.header("About BookCompare")
    st.markdown(f"""
BookCompare shows whether two textbooks share material, and where.

**How a comparison works**

1. Every book was converted from PDF into a tree (book → chapters → sections → passages)
   and every node was given an embedding (Qwen3-Embedding-8B) in `01_ingest.ipynb`.
2. For each passage of one book, Neo4j finds the closest passage in the other book with a
   vector index. A passage whose closest match has cosine ≥ {config.TWIN_COSINE} is a **twin**.
3. Word overlap is checked with runs of {config.SHINGLE_WORDS} words. A twin whose words are
   mostly found in the other book is **copied**; one with under {config.REWORDED_MAX_SHARE:.0%}
   of its word runs found is **reworded**.
4. The **twin rate** (share of passages with a twin, averaged over both directions) gives
   the verdict: ≥ {config.VERDICT_EDITION:.2f} very high overlap, ≥ {config.VERDICT_SHARED:.2f}
   substantial shared material, otherwise none.
5. **Topic similarity** is the cosine of the two whole-book vectors. It shows whether the
   books are on the same subject, not whether one was made from the other.

The thresholds were set on a collection of 15 open textbooks and should be checked again
on a new collection. The scores are leads for a person to review, not proof of copying.
""")
