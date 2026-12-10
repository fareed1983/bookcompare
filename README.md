# BookCompare

BookCompare shows if two pdf textbooks share material.
`01_ingest.ipynb` converts each PDF into a tree of chapters, sections and
passages. Then adds embeddings to nodes (Qwen3-Embedding-8B through LM Studio) and
stores the trees in Neo4j.

For any two books the tool shows

* a **verdict** (very high overlap / substantial shared material / none)
* **topic similarity** (cosine of the two whole-book vectors)
* the **twin rate**: the share of passages that have a near-identical passage
  (cosine ≥ .85) in the other book
* a **chapter map**: each chapter with its closest chapter in the other book,
* the **shared passages**, split into *copied* (the words match) and *reworded*
  (the meaning matches but the words do not)

All similarity searches run inside Neo4j with vector indexes.

notebook 03 writes `data/pair_labels.csv` and `outputs/tool_pair_results.csv`
which is read by notebook 04

The report's evaluation comes from these two files.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # then fill in the password
```

## Run order

1. **01_ingest.ipynb**: ingest pdf files from doc folder by using PyMuPdf and Docling then
   convert into tree structure and save into neo4j.
3. **02_prepare_indexes.ipynb**: stores corrected book titles, adds labels and vector
   indexes, then runs three checks. It detects any error and also
   prints the software versions for the report.
4. **03_compare_all_pairs.ipynb**: compares all 105 pairs and stores the results in
   Neo4j and in `outputs/tool_pair_results.csv`. Debug info written to `outputs/run_info.json`.
5. **04_evaluate.ipynb**: tests the three hypotheses and writes the verdict table,
   the threshold check, the scores of the derived pairs and the meaning-versus-word
   match counts (Table 19 of the report) to `outputs/`.
6. **The app**:

   ```bash
   streamlit run app/app.py
   ```

   then open http://localhost:8501.

## Tests

```bash
python -m pytest -q
```

The tests need no database: Neo4j is replaced by a small in-memory store and
Streamlit by a stub, so they check the logic and that every page of the app runs.

## Book titles

01 takes each title from the PDF metadata, or the file name if there is none, so some
titles are wrong (the three *Open Data Structures* editions share one title, and
*A Byte of Python* is stored as "Table of Contents"). The correct titles are in
`data/book_titles.csv`; notebook 02 stores them as `display_title`, and the app and
notebooks show them.

## Settings

All thresholds are in `bookcompare/config.py`:

| Setting | Value | Meaning |
|---|---|---|
| `MIN_PASSAGE_CHARS` | 80 | a passage is a leaf with at least this many characters |
| `TWIN_COSINE` | .85 | a passage with a best match at or above this is a twin |
| `SHINGLE_WORDS` | 5 | word-run length for word overlap |
| `COPY_SHARE` | .50 | a passage is copied if at least half its word runs occur in the other book |
| `REWORDED_MAX_SHARE` | .20 | a twin with fewer than this share of word runs found is reworded |
| `VERDICT_SHARED` | .10 | twin rate for "substantial shared material" |
| `VERDICT_EDITION` | .50 | twin rate for "very high overlap" |
| `CHAPTER_MATCH_COSINE` | .70 | a chapter counts as matched at or above this |

If you change `MIN_PASSAGE_CHARS`, run notebook 02 and then notebook 03 with
`REDO = True`.