"""Search over a Wikipedia snapshot in MongoDB Atlas Search, reproducing the study's SQLite FTS5 retrieval.

The index uses one analyzer that splits on every character that is not a letter, number or private-use character
(so "node.js" becomes "node" and "js") and folds case and accents, as FTS5's unicode61 tokenizer did; BM25 over
the title, short description and lead as one field; term frequencies only. Queries follow the study: the term's
words after stop-word removal, at most six; every word required, and any one word only when that finds nothing;
50 hits by score then article id; re-ranked by MiniLM similarity to the sentence the term appears in; top 3.

A search error or a search slower than five seconds is retried twice and then raised as `SearchOutage`, which the
worker handles as a dependency outage. An empty result is only ever "nothing matched".
"""
import hashlib
import json
import time

from pymongo.errors import PyMongoError

from screening import metrics
from screening.pipeline import query_words, rerank

INDEX_NAME = "wiki"
HITS, PASSAGES = 50, 3
SLOW_SECONDS = 5.0
RETRIES = 2

INDEX_DEFINITION = {
    "analyzer": "wiki",
    "searchAnalyzer": "wiki",
    "mappings": {"dynamic": False, "fields": {
        "_id": {"type": "number", "representation": "int64", "indexIntegers": True, "indexDoubles": False},
        "body": {"type": "string", "analyzer": "wiki", "searchAnalyzer": "wiki", "indexOptions": "freqs",
                 "store": False, "similarity": {"type": "bm25"}}}},
    "analyzers": [{"name": "wiki", "tokenizer": {"type": "regexSplit", "pattern": "[^\\p{L}\\p{N}\\p{Co}]+"},
                   "tokenFilters": [{"type": "icuFolding"}]}],
    "storedSource": {"include": ["body", "url", "revision"]},
}


class SearchOutage(RuntimeError):
    """The knowledge search failed or was too slow after its retries; the task returns to the queue."""


def definition_sha256(definition=INDEX_DEFINITION):
    return hashlib.sha256(json.dumps(definition, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _clause(words, mode):
    texts = [{"text": {"query": w, "path": "body", "matchCriteria": "all"}} for w in words]
    if mode == "all":
        return {"compound": {"must": texts}}
    return {"compound": {"should": texts, "minimumShouldMatch": 1}}


class KnowledgeSearch:
    """Search one snapshot collection. `encoder(texts)` returns L2-normalised vectors (the linker's MiniLM)."""

    def __init__(self, collection, encoder, clock=time.monotonic, sleep=time.sleep):
        self.collection, self.encoder, self.clock, self.sleep = collection, encoder, clock, sleep
        self.latencies = []
        self.urls = {}  # article title -> link, for citations

    def _run(self, words, mode):
        pipeline = [
            {"$search": {"index": INDEX_NAME, **_clause(words, mode), "returnStoredSource": True,
                         "sort": {"score": {"$meta": "searchScore", "order": -1}, "_id": 1}}},
            {"$limit": HITS},
        ]
        for attempt in range(RETRIES + 1):
            start = self.clock()
            try:
                docs = list(self.collection.aggregate(pipeline, maxTimeMS=int(SLOW_SECONDS * 1000)))
                elapsed = self.clock() - start
                self.latencies.append(elapsed)
                metrics.emit("search_latency_seconds", round(elapsed, 3))
                if elapsed <= SLOW_SECONDS:
                    return docs
            except PyMongoError:
                pass
            if attempt < RETRIES:
                self.sleep(0.5 * (attempt + 1))
        raise SearchOutage("knowledge search failed or exceeded 5 s after retries")

    def search(self, query, k=HITS):
        """Up to k hits as {id, title, description, abstract, url, revision}, in score then id order."""
        words = query_words(query)
        if not words:
            return []
        for mode in ("all", "any") if len(words) > 1 else ("all",):
            docs = self._run(words, mode)
            if docs:
                hits = [{"id": d["_id"], "title": d["body"][0], "description": d["body"][1] or None,
                         "abstract": d["body"][2], "url": d.get("url"), "revision": d.get("revision")}
                        for d in docs[:k]]
                self.urls.update((h["title"], h["url"]) for h in hits if h["url"])
                return hits
        self._confirm_index()
        return []

    def _confirm_index(self):
        """An empty answer counts as "nothing matched" only while the index is queryable: Atlas Search answers a
        query on a missing or dropped index with no hits rather than an error."""
        try:
            idx = list(self.collection.list_search_indexes(INDEX_NAME))
        except PyMongoError as e:
            raise SearchOutage("could not confirm the search index") from e
        if not idx or not idx[0].get("queryable"):
            raise SearchOutage("the search index is missing or not queryable")

    def __call__(self, term, context, k=PASSAGES):
        """The resolver's search: hits for the term, re-ranked by the sentence it appears in."""
        return rerank(self.search(term), context, self.encoder, k)


def check_snapshot(knowledge_db, pins):
    """None when the version's knowledge pins match a verified snapshot and its live index; otherwise the reason.
    `pins` holds collection, count, content_sha256 and index_sha256."""
    manifest = knowledge_db.snapshots.find_one({"collection": pins["collection"]})
    if manifest is None or manifest.get("status") != "verified":
        return "snapshot manifest missing or not verified"
    for field in ("count", "content_sha256", "index_sha256"):
        if manifest.get(field) != pins[field]:
            return f"snapshot {field} differs from the version's pin"
    live = [i for i in knowledge_db[pins["collection"]].list_search_indexes(INDEX_NAME)]
    if not live or not live[0].get("queryable"):
        return "search index missing or not queryable"
    if definition_sha256(live[0].get("latestDefinition") or {}) != pins["index_sha256"]:
        return "live search index definition differs from the version's pin"
    return None
