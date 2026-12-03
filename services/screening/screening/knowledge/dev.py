"""The development Wikipedia snapshot: the 2,673 articles agent U was shown in the parity fixture's study calls,
exported with their short descriptions from the full pinned snapshot (`tools/export_wiki_fixtures.py`, CC BY-SA
4.0), loaded through the same loader and search index as the full snapshot. Its pins are in `versions/v1-dev.json`.
Local and test stacks only."""
import tempfile
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parents[2] / "fixtures" / "wikipedia" / "dev_snapshot.parquet"


def passages():
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pq.read_table(SNAPSHOT)
    return t.append_column("modified", pa.array([0] * len(t), pa.timestamp("ms")))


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
