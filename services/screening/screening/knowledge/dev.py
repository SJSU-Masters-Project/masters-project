"""The development Wikipedia snapshot: every passage agent U was shown in the parity fixture's study calls (title
and lead, CC BY-SA 4.0), loaded through the same loader and search index as the full snapshot. Its pins are in
`versions/v1-dev.json`. Local and test stacks only."""
import json
import tempfile
from pathlib import Path
from urllib.parse import quote

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "parity"


def passages():
    import pandas as pd
    import pyarrow as pa
    rows = {}
    with open(FIXTURE / "u_calls.jsonl", encoding="utf-8") as f:
        for line in f:
            for p in json.loads(line)["passages"]:
                rows.setdefault(p["title"], p["lead"])
    revisions = pd.read_parquet(FIXTURE / "resolutions.parquet").dropna(subset=["passage"])
    revision = dict(zip(revisions.passage, revisions.revision.astype("int64")))
    titles = sorted(rows)
    return pa.table({
        "id": list(range(1, len(titles) + 1)), "title": titles, "description": [None] * len(titles),
        "abstract": [rows[t] for t in titles],
        "url": [f"https://en.wikipedia.org/wiki/{quote(t.replace(' ', '_'))}" for t in titles],
        "wikidata": [None] * len(titles), "revision": [int(revision.get(t, 0)) for t in titles],
        "modified": pa.array([0] * len(titles), pa.timestamp("ms"))})


def load_dev(db):
    """Load the snapshot into database `db` and return its manifest."""
    import pyarrow.parquet as pq

    from screening.knowledge import load as kload
    from screening.settings import is_development
    if not is_development():
        raise RuntimeError("the development snapshot is loaded only in a local or test environment")
    table = passages()
    with tempfile.TemporaryDirectory() as tmp:
        pq.write_table(table, Path(tmp) / "dev.parquet", compression="zstd")
        pins = {"repo": "parity fixture", "revision": "devfixture", "prefix": "", "expected_documents": len(table),
                "shards": {"dev.parquet": {"rows": len(table), "sha256": kload.sha256(Path(tmp) / "dev.parquet")}}}
        return kload.load(db, tmp, pins)
