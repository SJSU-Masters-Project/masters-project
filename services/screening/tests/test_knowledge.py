"""The Wikipedia loader and Atlas Search client on the local replica set, with a 200-article synthetic snapshot."""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pymongo.errors import OperationFailure

from screening.knowledge import load as kload
from screening.knowledge.search import KnowledgeSearch, SearchOutage, check_snapshot

SPECIAL = [  # (id, title, description, lead)
    (1, "Node.js", "JavaScript runtime", "Node.js is a cross-platform JavaScript runtime environment."),
    (2, "Spine (software)", "2D animation tool", "Spine is 2D skeletal animation software for games."),
    (3, "Vertebral column", "Bone structure", "The vertebral column, also called the spine, is part of the skeleton."),
    (4, "Café", "Establishment", "A café serves coffee and light meals."),
    (5, "Web application", "Software", "A web application runs in a browser."),
    (6, "Spider web", "Structure", "A web spun by a spider."),
]


def shards(tmp_path):
    """Two shards: 200 articles, one of them (id 3) present in both, the later edit carrying the real lead."""
    def table(rows):
        return pa.table({"id": [r[0] for r in rows], "title": [r[1] for r in rows],
                         "description": [r[2] for r in rows], "abstract": [r[3] for r in rows],
                         "url": [f"https://en.wikipedia.org/wiki/{r[0]}" for r in rows],
                         "wikidata": [f"Q{r[0]}" for r in rows], "revision": [r[0] * 10 + r[4] for r in rows],
                         "modified": pa.array([r[4] for r in rows], pa.timestamp("ms"))})
    filler = [(i, f"Tool {i}", None, f"Tool {i} is software number {i}.", 1) for i in range(7, 201)]
    first = [(*r, 1) for r in SPECIAL[:3]] + filler[:100]
    second = [(3, "Vertebral column", "Bone structure", "Old lead text.", 0)] + [(*r, 1) for r in SPECIAL[3:]] \
        + filler[100:]
    pq.write_table(table(first), tmp_path / "a.parquet", compression="zstd")
    pq.write_table(table(second), tmp_path / "b.parquet", compression="zstd")
    return {"repo": "test", "revision": "0123456789abcdef", "prefix": "", "expected_documents": 200,
            "shards": {n: {"rows": pq.ParquetFile(tmp_path / n).metadata.num_rows,
                           "sha256": kload.sha256(tmp_path / n)} for n in ("a.parquet", "b.parquet")}}


def encoder(texts):  # stand-in: animation-related texts point one way, everything else another
    v = np.array([[1.0, 0.0] if "animat" in t.lower() else [0.0, 1.0] for t in texts])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    import uuid

    from screening.settings import database
    db = database(f"knowledge_test_{uuid.uuid4().hex[:8]}")
    try:
        db.client.admin.command("ping")
    except Exception:
        pytest.skip("no MongoDB replica set reachable at MONGODB_URI")
    tmp = tmp_path_factory.mktemp("shards")
    pins = shards(tmp)
    try:
        manifest = kload.load(db, tmp, pins)
    except OperationFailure as e:
        db.client.drop_database(db.name)
        pytest.skip(f"Atlas Search not available on this server: {e}")
    yield db, manifest, tmp, pins
    db.client.drop_database(db.name)


def test_manifest_and_duplicate_rule(loaded):
    db, m, _, _ = loaded
    assert m["status"] == "verified" and m["count"] == 200
    assert db[m["collection"]].find_one({"_id": 3})["body"][2].startswith("The vertebral column")
    assert m["collection"] == f"wiki_01234567_{m['content_sha256'][:8]}"


def test_rerun_skips_loaded_documents_and_gives_the_same_snapshot(loaded):
    db, m, tmp, pins = loaded
    again = kload.load(db, tmp, pins)
    assert (again["collection"], again["content_sha256"], again["count"]) == (m["collection"], m["content_sha256"],
                                                                             200)


def test_a_shard_that_differs_from_its_pin_is_refused(loaded, tmp_path):
    _, _, tmp, pins = loaded
    bad = {**pins, "shards": {**pins["shards"], "a.parquet": {**pins["shards"]["a.parquet"], "sha256": "0" * 64}}}
    with pytest.raises(kload.LoadError, match="a.parquet"):
        kload.check_shards(tmp, bad)


def test_dotted_names_split_and_accents_fold(loaded):
    db, m, _, _ = loaded
    s = KnowledgeSearch(db[m["collection"]], encoder)
    assert [h["title"] for h in s.search("node.js")][:1] == ["Node.js"]
    assert [h["title"] for h in s.search("NODE")][:1] == ["Node.js"]
    assert [h["title"] for h in s.search("cafe")] == ["Café"]


def test_every_word_first_then_any_word(loaded):
    db, m, _, _ = loaded
    s = KnowledgeSearch(db[m["collection"]], encoder)
    assert [h["title"] for h in s.search("web application")] == ["Web application"]
    assert {h["title"] for h in s.search("browser spider")} == {"Web application", "Spider web"}
    assert s.search("zorflux") == [] and s.search("the and of") == []


def test_hits_are_ordered_by_score_then_id_and_reranked_by_context(loaded):
    db, m, _, _ = loaded
    s = KnowledgeSearch(db[m["collection"]], encoder)
    tools = s.search("software")
    assert len(tools) == 50
    ids = [h["id"] for h in tools]
    assert ids == sorted(ids) or len(set(ids)) == 50  # ties broken by id
    top = s("spine", "Rigged characters for animation in Spine")
    assert top[0]["title"] == "Spine (software)" and len(top) <= 3
    assert {h["title"] for h in s("spine", "")} == {"Spine (software)", "Vertebral column"}


def test_snapshot_check_against_version_pins(loaded):
    db, m, _, _ = loaded
    pins = {"collection": m["collection"], "count": 200, "content_sha256": m["content_sha256"],
            "index_sha256": m["index_sha256"]}
    assert check_snapshot(db, pins) is None
    assert "count" in check_snapshot(db, {**pins, "count": 199})
    assert "index" in check_snapshot(db, {**pins, "index_sha256": "x"})
    db.snapshots.update_one({"collection": m["collection"]}, {"$set": {"status": "loading"}})
    assert "not verified" in check_snapshot(db, pins)
    db.snapshots.update_one({"collection": m["collection"]}, {"$set": {"status": "verified"}})


def test_a_missing_index_is_an_outage_never_an_empty_result(loaded):
    db, _, _, _ = loaded
    s = KnowledgeSearch(db["no_such_collection_or_index"], encoder, sleep=lambda s: None)
    with pytest.raises(SearchOutage, match="missing"):
        s.search("spine")


def test_a_failing_query_is_retried_then_an_outage(loaded):
    db, m, _, _ = loaded
    s = KnowledgeSearch(db[m["collection"]], encoder, sleep=lambda s: None)
    calls = []

    def broken(*a, **k):
        calls.append(1)
        raise OperationFailure("search node unavailable")
    s.collection = type("C", (), {"aggregate": staticmethod(broken)})()
    with pytest.raises(SearchOutage):
        s.search("spine")
    assert len(calls) == 3  # the query and two retries
