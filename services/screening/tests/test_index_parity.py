"""The worker and the careers API create indexes on the same collections; an index both create must have the same
name and options, or whichever starts second fails."""
import importlib.util
from pathlib import Path

from screening import queue, retention

BACKEND = Path(__file__).resolve().parents[3] / "backend" / "api" / "indexes.py"


class Recorder:
    def __init__(self):
        self.made = {}

    def __getattr__(self, name):
        rec = self

        class Coll:
            def create_index(self, keys, **opts):
                keys = [(keys, 1)] if isinstance(keys, str) else list(keys)
                rec.made[(name, tuple(keys))] = opts
        return Coll()


def test_indexes_created_on_both_sides_agree():
    spec = importlib.util.spec_from_file_location("backend_indexes", BACKEND)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    api = {}
    for coll, models in mod.INDEXES.items():
        for m in models:
            doc = dict(m.document)
            api[(coll, tuple(doc.pop("key").items()))] = doc
    worker = Recorder()
    queue.ensure_indexes(worker)
    retention.ensure_indexes(worker)
    shared = set(api) & set(worker.made)
    assert shared, "expected the two sides to share some indexes"
    for key in shared:
        w = {k: v for k, v in worker.made[key].items()}
        a = api[key]
        assert w.get("name") == a.get("name") or (w.get("name") is None and a["name"] == "_".join(
            f"{f}_{d}" for f, d in key[1])), key
        assert bool(w.get("unique")) == bool(a.get("unique")), key
        assert w.get("expireAfterSeconds") == a.get("expireAfterSeconds"), key
