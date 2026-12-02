"""Load the pinned Wikipedia snapshot into the knowledge database and build its search index. Run once per
snapshot on a rented or temporary host, never on a laptop, signed in as the loader (the only database user that
can write the knowledge database).

    python -m screening.knowledge.load fetch <shard dir>            # lead sections of every pinned shard
    python -m screening.knowledge.load load <shard dir>             # steps 2 to 6 below; MONGODB_URI names the
                                                                    # knowledge cluster, KNOWLEDGE_DATABASE the db

1. Lead sections are extracted from the pinned Structured Wikipedia revision with the study's code; each shard's
   row count and SHA-256 must equal the pins (screening/knowledge/pins.json).
2. An article present in more than one shard keeps its most recently edited version (the first one seen on a tie,
   shards in name order), as the study's index did.
3. Inserts are unordered and keyed on the article id, so a rerun skips what is already loaded.
4. The collection is read back in id order and its content SHA-256 computed.
5. The search index is created; loading waits until it is queryable and its search count equals the document count.
6. A manifest is written to `snapshots`: revision, shard hashes, count, content SHA-256, index name and definition
   SHA-256, sizes, status `verified`.
"""
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from pymongo.errors import BulkWriteError
from pymongo.operations import SearchIndexModel

from screening.knowledge.search import INDEX_DEFINITION, INDEX_NAME, definition_sha256

PINS = json.loads((Path(__file__).parent / "pins.json").read_text())
COLUMNS = ["id", "title", "description", "abstract", "url", "wikidata", "revision", "modified"]
BATCH = 5000


class LoadError(RuntimeError):
    pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def lead_sections(t):
    """The columns the knowledge source keeps, for rows that have a lead section (the study's own function)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    t = pa.table({"id": t["identifier"], "title": t["name"], "description": t["description"],
                  "abstract": t["abstract"], "url": t["url"],
                  "wikidata": pc.struct_field(t["main_entity"], "identifier"),
                  "revision": pc.struct_field(t["version"], "identifier"), "modified": t["date_modified"]})
    return t.filter(pc.fill_null(pc.greater(pc.utf8_length(t["abstract"]), 0), False))


def fetch(out_dir, pins=PINS):
    """Write one parquet file of lead sections per pinned shard (step 1), then check them."""
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs, out_dir = HfFileSystem(), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = ["identifier", "name", "description", "abstract", "url", "main_entity", "version", "date_modified"]

    def shard(name):
        dest = out_dir / name
        if not dest.exists():  # finished shards are kept, so an interrupted run resumes
            src = pq.ParquetFile(fs.open(f"datasets/{pins['repo']}@{pins['revision']}/{pins['prefix']}{name}"))
            part, writer = dest.with_suffix(".part"), None
            for i in range(src.num_row_groups):
                t = lead_sections(src.read_row_group(i, columns=columns))
                writer = writer or pq.ParquetWriter(part, t.schema, compression="zstd")
                writer.write_table(t)
            writer.close()
            part.rename(dest)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(shard, sorted(pins["shards"])))
    check_shards(out_dir, pins)


def check_shards(shard_dir, pins=PINS):
    import pyarrow.parquet as pq
    for name, pin in sorted(pins["shards"].items()):
        path = Path(shard_dir) / name
        if not path.exists():
            raise LoadError(f"shard {name} is missing")
        rows = pq.ParquetFile(path).metadata.num_rows
        if rows != pin["rows"] or sha256(path) != pin["sha256"]:
            raise LoadError(f"shard {name} does not match its pin (rows {rows}, expected {pin['rows']})")


def collection_name(revision, content_sha256):
    return f"wiki_{revision[:8]}_{content_sha256[:8]}"


def winners(shard_dir, names):
    """{article id: (shard index, row index)} of the version each article keeps (step 2)."""
    import pyarrow.parquet as pq
    best = {}
    for si, name in enumerate(names):
        t = pq.read_table(Path(shard_dir) / name, columns=["id", "modified"])
        for ri, (aid, mod) in enumerate(zip(t.column("id").to_pylist(), t.column("modified").to_pylist())):
            if aid not in best or mod > best[aid][0]:
                best[aid] = (mod, si, ri)
    return {aid: (si, ri) for aid, (_, si, ri) in best.items()}


def document(row):
    return {"_id": row["id"], "body": [row["title"], row["description"] or "", row["abstract"]], "url": row["url"],
            "wikidata": row["wikidata"], "revision": row["revision"]}


def content_sha256(coll):
    """SHA-256 over every document in id order, each as canonical JSON (step 4)."""
    h = hashlib.sha256()
    for d in coll.find({}, sort=[("_id", 1)], batch_size=10_000):
        h.update(json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode() + b"\n")
    return h.hexdigest()


def insert(coll, docs):
    """Unordered insert that skips documents already present (step 3)."""
    try:
        coll.insert_many(docs, ordered=False)
    except BulkWriteError as e:
        if any(err["code"] != 11000 for err in e.details["writeErrors"]):
            raise


def build_index(coll, expected, timeout=6 * 3600, poll=10):
    """Create the search index and wait until it is queryable and counts every document (step 5)."""
    if not list(coll.list_search_indexes(INDEX_NAME)):
        coll.create_search_index(SearchIndexModel(definition=INDEX_DEFINITION, name=INDEX_NAME))
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        idx = (list(coll.list_search_indexes(INDEX_NAME)) or [{}])[0]
        if idx.get("queryable"):
            counted = list(coll.aggregate([{"$searchMeta": {"index": INDEX_NAME, "exists": {"path": "body"},
                                                            "count": {"type": "total"}}}]))
            if counted and counted[0]["count"]["total"] == expected:
                return idx
        time.sleep(poll)
    raise LoadError("the search index did not become queryable with every document counted")


def load(db, shard_dir, pins=PINS, staging="wiki_loading"):
    """Steps 2 to 6 into database `db`. Returns the manifest."""
    import pyarrow.parquet as pq
    check_shards(shard_dir, pins)
    names = sorted(pins["shards"])
    keep = winners(shard_dir, names)
    if len(keep) != pins["expected_documents"]:
        raise LoadError(f"{len(keep)} articles after removing duplicates, expected {pins['expected_documents']}")
    coll = db[staging]
    for si, name in enumerate(names):
        offset = 0
        for batch in pq.ParquetFile(Path(shard_dir) / name).iter_batches(batch_size=BATCH, columns=COLUMNS):
            rows = batch.to_pylist()
            docs = [document(r) for ri, r in enumerate(rows, offset) if keep.get(r["id"]) == (si, ri)]
            offset += len(rows)
            if docs:
                insert(coll, docs)
    count = coll.count_documents({})
    if count != pins["expected_documents"]:
        raise LoadError(f"{count} documents loaded, expected {pins['expected_documents']}")
    digest = content_sha256(coll)
    name = collection_name(pins["revision"], digest)
    if name not in db.list_collection_names():
        coll.rename(name)
    coll = db[name]
    idx = build_index(coll, count)
    stats = db.command("collStats", name)
    manifest = {"collection": name, "revision": pins["revision"],
                "shards": {k: v["sha256"] for k, v in pins["shards"].items()}, "count": count,
                "content_sha256": digest, "index_name": INDEX_NAME,
                "index_sha256": definition_sha256(idx.get("latestDefinition") or INDEX_DEFINITION),
                "sizes": {"data_bytes": stats.get("size"), "storage_bytes": stats.get("storageSize")},
                "status": "verified", "verified_at": datetime.now(UTC)}
    db.snapshots.replace_one({"collection": name}, manifest, upsert=True)
    return manifest


def main(argv):
    import os

    from screening.settings import database
    if argv[:1] == ["fetch"] and len(argv) == 2:
        fetch(argv[1])
        print("every shard matches its pin")
    elif argv[:1] == ["load"] and len(argv) == 2:
        m = load(database(os.environ.get("KNOWLEDGE_DATABASE", "knowledge")), argv[1])
        print(json.dumps({k: v for k, v in m.items() if k != "shards"}, default=str, indent=2))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
