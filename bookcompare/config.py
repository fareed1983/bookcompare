# Settings shared by the notebooks and the app except notebook_01


from os import getenv

# load env from .env in project root folder
try:
    from dotenv import find_dotenv, load_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except ImportError:  # if no .env then use environment variable
    pass

# Connection information
NEO4J_URI = getenv("NEO4J_URI", "neo4j://localhost:7687")
NEO4J_USERNAME = getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = getenv("NEO4J_DATABASE", "neo4j")

# From Cypher 25 SEARCH clause (Neo4j 2026.01) else  db.index.vector.queryNodes older versions
SEARCH_MODE = getenv("BOOKCOMPARE_SEARCH_MODE", "search_clause")

# Select the nods to compare
MIN_PASSAGE_CHARS = 80      # minimum characters of leaf nodes to use
CHAPTER_DEPTH = 1           # chapters are at level lower to root node

# What thresholds to use
TWIN_COSINE = 0.85          # cosine >= this value means passage considered twin
CHAPTER_MATCH_COSINE = 0.70 # cosine >= this value to say chapter is matching
SHINGLE_WORDS = 5           # sequence n words to used to compare word-copying
COPY_SHARE = 0.50           # if >= this share of shingles a passage is detected copied
REWORDED_MAX_SHARE = 0.20   # twin with < this share of shingles found detect reworded

# Decision basis of pair twin rate (mean both sides compare)
VERDICT_SHARED = 0.10
VERDICT_EDITION = 0.50

# Batch sizes
SEARCH_BATCH = 500          # passages used in one query to Neo4j
WRITE_BATCH = 2000          # relationships posted in one query


# Name of vector index: 'psg', 'chap' or 'root'
def index_name(kind: str, book_id: int | None = None) -> str:
    if kind == "root":
        return "bc_root"
    return f"bc_{kind}_{int(book_id)}"


# Label added to nodes for each book to have unique index
def label_name(kind: str, book_id: int | None = None) -> str:
    if kind == "root":
        return "BcRoot"
    prefix = {"psg": "BcPsg", "chap": "BcChap"}[kind]
    return f"{prefix}{int(book_id)}"
