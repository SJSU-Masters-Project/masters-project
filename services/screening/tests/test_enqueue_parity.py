"""The careers API enqueues with its own copy of the enqueue rule (backend/api/task_queue.py, free of Django).
Both must build identical task documents in every state a task can be in."""
import importlib.util
from pathlib import Path

import pytest
from bson import ObjectId

from screening import queue as q
from screening import versions

BACKEND = Path(__file__).resolve().parents[3] / "backend" / "api" / "task_queue.py"


@pytest.fixture(scope="module")
def api_queue():
    spec = importlib.util.spec_from_file_location("api_task_queue", BACKEND)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VOLATILE = {"_id", "created_at", "updated_at", "run_after"}


def _state(db, enqueue, prior, kind):
    db.tasks.delete_many({})
    uid, rid = ObjectId(), ObjectId()
    db.users.insert_one({"_id": uid, "status": "active"})
    db.resumes.insert_one({"_id": rid, "deleted_at": None})
    if prior is not None:
        db.tasks.insert_one({"kind": kind, "key": "k", "status": prior, "attempts": 3, "priority": 1,
                             "pipeline_version": "old", "outcome": "x", "rerun": False, "progress": {"n": 1},
                             "last_error": "e", "outage_since": None, "user_id": uid, "resume_id": rid,
                             "company_id": None, "run_after": q.now(), "created_at": q.now()})
    doc = enqueue(db, kind, "k", user_id=uid, resume_id=rid, priority=0)
    return {k: v for k, v in doc.items() if k not in VOLATILE | {"user_id", "resume_id"}}


@pytest.mark.parametrize("prior", [None, "queued", "running", "done", "cancelled", "dead"])
@pytest.mark.parametrize("kind", ["resume.extract", "resume.purge"])
def test_api_and_worker_build_the_same_task(db, api_queue, prior, kind):
    versions.bootstrap(db, "v1-off")
    assert _state(db, q.enqueue, prior, kind) == _state(db, api_queue.enqueue, prior, kind)
