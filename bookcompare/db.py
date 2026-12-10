"""Use the grpah database written by 01_ingest.ipynb:

Which saved in the following schema:

    (:Book {book_id, title})-[:HAS_ROOT]->(:DocNode)
    (:DocNode {node_id, book_id, depth, is_toc, is_leaf, chars, text, vector, ...})
        -[:HAS_CHILD {position}]->(:DocNode)

We add the following:

    extra labels   BcRoot, BcChap<id>, BcPsg<id>  (for unique index per book)
    vector index   bc_root, bc_chap_<id>, bc_psg_<id>
    relationships  (:DocNode)-[:BEST_MATCH {to_book, cosine, share}]->(:DocNode)
                   (:DocNode)-[:CHAPTER_MATCH {to_book, cosine}]->(:DocNode)
                   (:Book)-[:COMPARED {root_cos, twin_rate, ...}]->(:Book)

Similarity computed in Neo4j using vector search clause
"""

import math
import time

from . import config
from .measures import score_to_cosine


def _chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]

# Store null as Neo4j cannot store NaN
def _clean(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


# Return the last number of the node '6.4.1' will return 1
def chapter_position(node_id: str) -> int:
    return int(node_id.split(".")[-1])


# Return chapter number of node
def chapter_id_of(node_id: str) -> str:
    parts = node_id.split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else node_id


# Wrapper over Neo4j driver
class Neo4jStore:

    def __init__(self, driver=None, database: str = config.NEO4J_DATABASE,
                 search_mode: str = config.SEARCH_MODE):
        if driver is None:
            from neo4j import GraphDatabase
            driver = GraphDatabase.driver(config.NEO4J_URI,
                                          auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD))
            driver.verify_connectivity()
        self.driver = driver
        self.database = database
        self.search_mode = search_mode
        self._root_cos = None

    def close(self):
        self.driver.close()

    def run(self, query: str, **params):
        records, _, _ = self.driver.execute_query(query, parameters_=params, database_=self.database)
        return [r.data() for r in records]

    def books(self) -> list[dict]:
        return self.run("""
            MATCH (b:Book)
            RETURN b.book_id AS book_id, coalesce(b.display_title, b.title) AS title,
                   b.title AS stored_title
            ORDER BY book_id
        """)
        
    # Store a corrected title on Book node
    def set_display_titles(self, titles: dict) -> int:
        rows = [{"book_id": int(k), "title": str(v).strip()} for k, v in titles.items()]
        result = self.run("""
            UNWIND $rows AS r
            MATCH (b:Book {book_id: r.book_id})
            SET b.display_title = r.title
            RETURN count(b) AS n
        """, rows=rows)
        return result[0]["n"] if result else 0

    # Will return 4096 in our case
    def vector_dimension(self) -> int:
        rows = self.run("""
            MATCH (n:DocNode) WHERE n.vector IS NOT NULL
            RETURN size(n.vector) AS dim LIMIT 1
        """)
        return int(rows[0]["dim"])

    # One-time create range indexes by node_id
    def create_lookup_indexes(self) -> list[str]:
        messages = []
        for name, target in [("bc_docnode_node_id", "(n:DocNode) ON (n.node_id)"),
                             ("bc_docnode_book_id", "(n:DocNode) ON (n.book_id)"),
                             ("bc_book_book_id", "(n:Book) ON (n.book_id)")]:
            try:
                self.run(f"CREATE INDEX {name} IF NOT EXISTS FOR {target}")
                messages.append(f"{name}: ok")
            except Exception as exc:  # if index already exists
                messages.append(f"{name}: skipped ({exc.__class__.__name__})")
        return messages
        
    # Add additional labels to match indexes
    def label_nodes(self, min_chars: int = config.MIN_PASSAGE_CHARS) -> list[dict]:
        self.run("MATCH (n:BcRoot) REMOVE n:BcRoot")
        self.run("MATCH (:Book)-[:HAS_ROOT]->(r:DocNode) SET r:BcRoot")
        counts = []
        for b in self.books():
            bid = int(b["book_id"])
            psg, chap = config.label_name("psg", bid), config.label_name("chap", bid)
            self.run(f"MATCH (n:{psg}) REMOVE n:{psg}")
            self.run(f"MATCH (n:{chap}) REMOVE n:{chap}")
            n_psg = self.run(f"""
                MATCH (n:DocNode {{book_id: $bid}})
                WHERE n.is_leaf AND n.chars >= $min_chars AND n.vector IS NOT NULL
                SET n:{psg}
                RETURN count(n) AS n
            """, bid=bid, min_chars=min_chars)[0]["n"]
            n_chap = self.run(f"""
                MATCH (n:DocNode {{book_id: $bid, depth: $depth}})
                WHERE n.vector IS NOT NULL
                SET n:{chap}
                RETURN count(n) AS n
            """, bid=bid, depth=config.CHAPTER_DEPTH)[0]["n"]
            counts.append({"book_id": bid, "title": b["title"], "chapters": n_chap, "passages": n_psg})
        return counts

    # Make one vector index for per root of each book also one chapter and one passage vector index for each book
    def create_vector_indexes(self, dimension: int) -> list[str]:
        created = []
        targets = [(config.index_name("root"), config.label_name("root"))]
        for b in self.books():
            bid = int(b["book_id"])
            targets.append((config.index_name("chap", bid), config.label_name("chap", bid)))
            targets.append((config.index_name("psg", bid), config.label_name("psg", bid)))
        for name, label in targets:
            self.run(f"""
                CREATE VECTOR INDEX {name} IF NOT EXISTS
                FOR (n:{label}) ON n.vector
                OPTIONS {{ indexConfig: {{
                    `vector.dimensions`: {int(dimension)},
                    `vector.similarity_function`: 'cosine'
                }} }}
            """)
            created.append(name)
        return created
        

    # Wait until every bc_ index is usable
    def wait_for_indexes(self, timeout_s: int = 1800, poll_s: int = 5) -> list[dict]:
        start = time.time()
        while True:
            rows = self.run("""
                SHOW INDEXES YIELD name, state, populationPercent
                WHERE name STARTS WITH 'bc_'
                RETURN name, state, populationPercent
            """)
            if rows and all(r["state"] == "ONLINE" for r in rows):
                return rows
            if time.time() - start > timeout_s:
                raise TimeoutError(f"Indexes not online after {timeout_s} s: {rows}")
            time.sleep(poll_s)

    # Reading
    def passages(self, book_id: int) -> list[dict]:
        label = config.label_name("psg", book_id)
        return self.run(f"""
            MATCH (n:{label})
            RETURN n.node_id AS node_id, n.text AS text, n.chars AS chars
            ORDER BY node_id
        """)

    def chapters(self, book_id: int) -> list[dict]:
        rows = self.run("""
            MATCH (b:Book {book_id: $bid})-[:HAS_ROOT]->(:DocNode)-[h:HAS_CHILD]->(c:DocNode)
            RETURN c.node_id AS node_id, c.text AS title, h.position AS position
            ORDER BY position
        """, bid=int(book_id))
        for r in rows:
            r["title"] = (r["title"] or "").strip().splitlines()[0] if r["title"] else ""
        return rows

    def book_texts(self, book_id: int) -> list[str]:
        rows = self.run("""
            MATCH (n:DocNode {book_id: $bid})
            RETURN n.text AS text
        """, bid=int(book_id))
        return [r["text"] or "" for r in rows]

    # Searching
    def _search_query(self, index: str, k: int) -> str:
        if self.search_mode == "search_clause":
            return f"""
                CYPHER 25
                UNWIND $ids AS nid
                MATCH (p:DocNode {{node_id: nid}})
                MATCH (q)
                  SEARCH q IN (
                    VECTOR INDEX {index}
                    FOR p.vector
                    LIMIT {int(k)}
                  ) SCORE AS score
                RETURN nid AS src, q.node_id AS dst, q.book_id AS dst_book, score
            """
        if self.search_mode == "procedure":
            return f"""
                UNWIND $ids AS nid
                MATCH (p:DocNode {{node_id: nid}})
                CALL db.index.vector.queryNodes('{index}', {int(k)}, p.vector)
                YIELD node, score
                RETURN nid AS src, node.node_id AS dst, node.book_id AS dst_book, score
            """
        raise ValueError(f"Unknown search mode {self.search_mode!r}")
        
    # For src nodes search nearest node in another book. Returns dict per src with src, dst and cosine (k = 1)
    def search(self, kind: str, src_ids: list[str], target_book: int, k: int = 1) -> list[dict]:


        index = config.index_name(kind, target_book)
        query = self._search_query(index, k)
        best: dict[str, dict] = {}
        for chunk in _chunks(list(src_ids), config.SEARCH_BATCH):
            for r in self.run(query, ids=chunk):
                cos = score_to_cosine(r["score"])
                if r["src"] not in best or cos > best[r["src"]]["cosine"]:
                    best[r["src"]] = {"src": r["src"], "dst": r["dst"], "cosine": cos}
        return [best[s] for s in src_ids if s in best]
        
    # Cosine of each pair of root vectors starting from root index
    def root_cosines(self) -> dict[tuple[int, int], float]:
        if self._root_cos is None:
            roots = self.run("""
                MATCH (b:Book)-[:HAS_ROOT]->(r:DocNode)
                RETURN b.book_id AS book_id, r.node_id AS node_id
            """)
            book_of = {r["node_id"]: int(r["book_id"]) for r in roots}
            query = self._search_query(config.index_name("root"), len(roots))
            result = {}
            for r in self.run(query, ids=list(book_of)):
                a, b = book_of[r["src"]], int(r["dst_book"])
                if a != b:
                    result[(a, b)] = score_to_cosine(r["score"])
            self._root_cos = result
        return self._root_cos

    def root_cosine(self, a: int, b: int) -> float:
        rc = self.root_cosines()
        return rc.get((a, b), rc.get((b, a), float("nan")))

    # Index should return 1.0 self & 0.0 for negated root then cosine = 2 * score - 1
    def check_score_scale(self) -> dict:
        roots = self.run("""
            MATCH (b:Book)-[:HAS_ROOT]->(r:DocNode)
            RETURN b.book_id AS book_id, r.node_id AS node_id, r.vector AS vector
            ORDER BY book_id LIMIT 1
        """)
        n = len(self.books())
        own = roots[0]
        vec = [float(x) for x in own["vector"]]
        if self.search_mode == "search_clause":
            q = f"""
                CYPHER 25
                MATCH (q)
                  SEARCH q IN (VECTOR INDEX {config.index_name('root')} FOR $vec LIMIT {n})
                  SCORE AS score
                RETURN q.node_id AS node_id, score
            """
        else:
            q = f"""
                CALL db.index.vector.queryNodes('{config.index_name('root')}', {n}, $vec)
                YIELD node, score
                RETURN node.node_id AS node_id, score
            """
        same = {r["node_id"]: r["score"] for r in self.run(q, vec=vec)}
        negated = {r["node_id"]: r["score"] for r in self.run(q, vec=[-x for x in vec])}
        result = {
            "book_id": own["book_id"],
            "score_with_own_vector": same.get(own["node_id"]),
            "score_with_negated_vector": negated.get(own["node_id"]),
        }
        result["ok"] = (result["score_with_own_vector"] is not None
                        and abs(result["score_with_own_vector"] - 1.0) < 1e-3
                        and result["score_with_negated_vector"] is not None
                        and abs(result["score_with_negated_vector"]) < 1e-3)
        return result

    # Should return one search result per query vector
    def check_one_answer_per_query(self) -> dict:
        roots = self.run("MATCH (:Book)-[:HAS_ROOT]->(r:DocNode) RETURN r.node_id AS node_id")
        ids = [r["node_id"] for r in roots]
        rows = self.run(self._search_query(config.index_name("root"), 1), ids=ids)
        srcs = [r["src"] for r in rows]
        return {"queries": len(ids), "answers": len(rows),
                "ok": len(rows) == len(ids) and set(srcs) == set(ids)}

    # Write the stored matches from book a into book b
    def save_matches(self, a: int, b: int, passage_rows: list[dict], chapter_rows: list[dict]):
        self.run("""
            MATCH (:DocNode {book_id: $a})-[m:BEST_MATCH|CHAPTER_MATCH {to_book: $b}]->()
            DELETE m
        """, a=int(a), b=int(b))
        for chunk in _chunks(passage_rows, config.WRITE_BATCH):
            self.run("""
                UNWIND $rows AS r
                MATCH (p:DocNode {node_id: r.src})
                MATCH (q:DocNode {node_id: r.dst})
                CREATE (p)-[:BEST_MATCH {to_book: $b, cosine: r.cosine, share: r.share}]->(q)
            """, rows=[{"src": r["src"], "dst": r["dst"], "cosine": r["cosine"],
                        "share": r["share"]} for r in chunk], b=int(b))
        self.run("""
            UNWIND $rows AS r
            MATCH (p:DocNode {node_id: r.src})
            MATCH (q:DocNode {node_id: r.dst})
            CREATE (p)-[:CHAPTER_MATCH {to_book: $b, cosine: r.cosine}]->(q)
        """, rows=[{"src": r["src"], "dst": r["dst"], "cosine": r["cosine"]}
                   for r in chapter_rows], b=int(b))

    def save_pair(self, summary: dict):
        """Store the pair summary on a COMPARED relationship from the lower to the higher id."""
        a, b = int(summary["a"]), int(summary["b"])
        props = {k: _clean(v) for k, v in summary.items() if k not in ("a", "b")}
        props["computed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.run("""
            MATCH (x:Book {book_id: $a}), (y:Book {book_id: $b})
            MERGE (x)-[c:COMPARED]->(y)
            SET c = $props
        """, a=min(a, b), b=max(a, b), props=props)

    # Reading results
    def read_pairs(self) -> list[dict]:
        rows = self.run("""
            MATCH (x:Book)-[c:COMPARED]->(y:Book)
            RETURN x.book_id AS a, y.book_id AS b, properties(c) AS props
            ORDER BY a, b
        """)
        return [{"a": r["a"], "b": r["b"], **r["props"]} for r in rows]

    def read_pair(self, a: int, b: int) -> dict | None:
        rows = self.run("""
            MATCH (x:Book {book_id: $a})-[c:COMPARED]->(y:Book {book_id: $b})
            RETURN properties(c) AS props
        """, a=min(a, b), b=max(a, b))
        if not rows:
            return None
        props = dict(rows[0]["props"])
        if a > b:  # the stored direction is lower id -> higher id; swap the directional fields
            for left, right in [("twin_rate_ab", "twin_rate_ba"), ("n_passages_a", "n_passages_b"),
                                ("n_twins_ab", "n_twins_ba"), ("n_copied_ab", "n_copied_ba"),
                                ("n_reworded_ab", "n_reworded_ba")]:
                props[left], props[right] = props.get(right), props.get(left)
        return {"a": a, "b": b, **props}

    def read_chapter_map(self, a: int, b: int) -> list[dict]:
        rows = self.run("""
            MATCH (c:DocNode {book_id: $a})-[m:CHAPTER_MATCH {to_book: $b}]->(t:DocNode)
            RETURN c.node_id AS src, c.text AS src_title, t.node_id AS dst, t.text AS dst_title,
                   m.cosine AS cosine
        """, a=int(a), b=int(b))
        for r in rows:
            r["pos_a"], r["pos_b"] = chapter_position(r["src"]), chapter_position(r["dst"])
            r["src_title"] = (r["src_title"] or "").strip().splitlines()[0] if r["src_title"] else ""
            r["dst_title"] = (r["dst_title"] or "").strip().splitlines()[0] if r["dst_title"] else ""
        return sorted(rows, key=lambda r: r["pos_a"])

    def read_passages(self, a: int, b: int) -> list[dict]:
        rows = self.run("""
            MATCH (p:DocNode {book_id: $a})-[m:BEST_MATCH {to_book: $b}]->(q:DocNode)
            RETURN p.node_id AS src, p.text AS src_text, q.node_id AS dst, q.text AS dst_text,
                   m.cosine AS cosine, m.share AS share
        """, a=int(a), b=int(b))
        titles_a = {c["node_id"]: c["title"] for c in self.chapters(a)}
        titles_b = {c["node_id"]: c["title"] for c in self.chapters(b)}
        for r in rows:
            r["src_chapter"] = titles_a.get(chapter_id_of(r["src"]), "")
            r["dst_chapter"] = titles_b.get(chapter_id_of(r["dst"]), "")
        return rows
