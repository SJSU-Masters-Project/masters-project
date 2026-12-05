"""The queue rules, against a real replica set."""
import threading
from datetime import timedelta

import pytest
from bson import ObjectId

from screening import queue as q
from screening import versions


@pytest.fixture
def setup(db):
    q.ensure_indexes(db)
    versions.bootstrap(db, "v1-off")
    uid, rid = ObjectId(), ObjectId()
    db.users.insert_one({"_id": uid, "status": "active"})
    db.resumes.insert_one({"_id": rid, "user_id": uid, "deleted_at": None})
    return db, uid, rid


def _task(db, uid, rid, kind="resume.extract", key=None):
    return q.enqueue(db, kind, key or str(rid), user_id=uid, resume_id=rid)


def _lease(db):
    return q.lease(db, q.WORKER_KINDS, "v1-off")


def test_two_concurrent_leases_have_one_winner(setup):
    db, uid, rid = setup
    _task(db, uid, rid)
    got, barrier = [], threading.Barrier(8)

    def take():
        barrier.wait()
        got.append(_lease(db))

    threads = [threading.Thread(target=take) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(t is not None for t in got) == 1


def test_enqueue_for_an_inactive_user_or_deleted_resume_creates_no_task_but_purges_are_created(setup):
    db, uid, rid = setup
    db.resumes.update_one({"_id": rid}, {"$set": {"deleted_at": q.now()}})
    assert _task(db, uid, rid) is None
    db.users.update_one({"_id": uid}, {"$set": {"status": "deleting"}})
    assert q.enqueue(db, "resume.extract", "other", user_id=uid) is None
    purge = q.enqueue(db, "resume.purge", str(rid), user_id=uid, resume_id=rid)
    assert purge["status"] == "queued"
    assert q.lease(db, q.PURGE_KINDS)["kind"] == "resume.purge"


def test_enqueue_onto_done_requeues_with_counters_cleared_and_onto_dead_stays_dead(setup):
    db, uid, rid = setup
    t = _task(db, uid, rid)
    db.tasks.update_one({"_id": t["_id"]}, {"$set": {"status": "done", "attempts": 3, "outcome": "x",
                                                     "progress": {"n": 1}}})
    again = _task(db, uid, rid)
    assert (again["status"], again["attempts"], again["outcome"], again["progress"]) == ("queued", 0, None, None)
    db.tasks.update_one({"_id": t["_id"]}, {"$set": {"status": "dead"}})
    assert _task(db, uid, rid)["status"] == "dead"


def test_a_task_leased_after_its_resume_is_deleted_is_cancelled_before_any_work(setup):
    db, uid, rid = setup
    _task(db, uid, rid)
    task = _lease(db)
    db.resumes.update_one({"_id": rid}, {"$set": {"deleted_at": q.now()}})
    assert q.cancel_if_owner_gone(db, task)
    assert db.tasks.find_one({"_id": task["_id"]})["status"] == "cancelled"


def test_completion_writes_results_and_ends_done(setup):
    db, uid, rid = setup
    _task(db, uid, rid)
    task = _lease(db)
    assert q.complete(db, task, lambda s: db.results.insert_one({"r": 1}, session=s) and None) == "done"
    assert db.results.count_documents({}) == 1 and db.tasks.find_one()["status"] == "done"


def test_a_deletion_committed_during_completion_cancels_it_and_nothing_is_written(setup, monkeypatch):
    db, uid, rid = setup
    _task(db, uid, rid)
    task = _lease(db)
    original, calls = q._touch_owner, []

    def touch(db_, task_, session):
        calls.append(1)
        if len(calls) == 1:  # another client deletes the account after this transaction has started
            db.users.update_one({"_id": uid}, {"$set": {"status": "deleting"}})
        original(db_, task_, session)

    monkeypatch.setattr(q, "_touch_owner", touch)
    write = lambda session: db.results.insert_one({"r": 1}, session=session) and None  # noqa: E731
    assert q.complete(db, task, write) == "cancelled"
    # the write to the user document conflicted, the driver retried, and the retry saw the deletion
    assert db.results.count_documents({}) == 0
    assert db.tasks.find_one({"_id": task["_id"]})["status"] == "cancelled"


def test_a_stale_completion_or_failure_after_the_lease_moved_on_is_discarded(setup):
    db, uid, rid = setup
    _task(db, uid, rid)
    task = _lease(db)
    db.tasks.update_one({"_id": task["_id"]}, {"$set": {"lease_until": q.now() - timedelta(minutes=1)}})
    q.sweep(db)
    newer = _lease(db)
    assert newer["lease_token"] != task["lease_token"]
    assert q.complete(db, task, lambda s: db.results.insert_one({"r": 1}, session=s) and None) == "stale"
    assert q.fail(db, task, "boom") == "stale"
    assert db.results.count_documents({}) == 0
    assert db.tasks.find_one({"_id": task["_id"]})["status"] == "running"


def test_rerun_runs_the_task_once_more_then_done(setup):
    db, uid, rid = setup
    _task(db, uid, rid)
    task = _lease(db)
    _task(db, uid, rid)  # asked again while running
    assert db.tasks.find_one()["rerun"] is True
    q.complete(db, task, lambda s: None)
    after = db.tasks.find_one()
    assert (after["status"], after["rerun"], after["attempts"]) == ("queued", False, 0)
    q.complete(db, _lease(db), lambda s: None)
    assert db.tasks.find_one()["status"] == "done"


def test_an_expired_lease_of_a_retired_version_returns_to_the_queue_and_is_restamped(setup):
    db, uid, rid = setup
    _task(db, uid, rid)
    task = _lease(db)
    versions.dev_activate(db, "v1")
    db.tasks.update_one({"_id": task["_id"]}, {"$set": {"lease_until": q.now() - timedelta(seconds=1)}})
    q.sweep(db)
    back = db.tasks.find_one({"_id": task["_id"]})
    assert (back["status"], back["pipeline_version"]) == ("queued", "v1")
    assert q.lease(db, q.WORKER_KINDS, "v1")["_id"] == task["_id"]


def test_a_task_past_thirty_minutes_cannot_renew(setup):
    db, uid, rid = setup
    _task(db, uid, rid)
    task = _lease(db)
    assert q.renew(db, task)
    task["leased_at"] = q.now() - timedelta(minutes=31)
    assert not q.renew(db, task)


def test_failures_back_off_then_the_fifth_is_dead_with_its_effect(setup):
    db, uid, rid = setup
    seen = []
    q.DEAD_EFFECTS["resume.extract"] = lambda db_, task, session: seen.append(task["_id"])
    try:
        t = _task(db, uid, rid)
        for i in range(5):
            db.tasks.update_one({"_id": t["_id"]}, {"$set": {"run_after": q.now()}})
            task = _lease(db)
            assert q.fail(db, task, "boom") == ("dead" if i == 4 else "queued")
        assert db.tasks.find_one()["status"] == "dead" and seen == [t["_id"]]
    finally:
        q.DEAD_EFFECTS.pop("resume.extract")


def test_an_outage_on_the_fifth_attempt_takes_the_attempt_back_and_after_24_hours_it_counts(setup):
    db, uid, rid = setup
    t = _task(db, uid, rid)
    db.tasks.update_one({"_id": t["_id"]}, {"$set": {"attempts": 4}})
    task = _lease(db)
    assert task["attempts"] == 5
    assert q.outage(db, task, "endpoint down") == "queued"
    back = db.tasks.find_one()
    assert back["attempts"] == 4 and back["outage_since"] is not None
    db.tasks.update_one({"_id": t["_id"]}, {"$set": {"run_after": q.now(),
                                                     "outage_since": q.now() - timedelta(hours=25)}})
    task = _lease(db)
    assert q.outage(db, task, "endpoint down") == "dead"


def test_a_queued_version_reprocess_of_a_retired_version_is_superseded_not_restamped(setup):
    db, uid, rid = setup
    q.enqueue(db, "version.reprocess", "v1-off")
    versions.dev_activate(db, "v1")
    q.sweep(db)
    t = db.tasks.find_one({"kind": "version.reprocess"})
    assert (t["status"], t["outcome"], t["pipeline_version"]) == ("done", "superseded", "v1-off")


def test_release_returns_the_task_and_its_attempt(setup):
    db, uid, rid = setup
    _task(db, uid, rid)
    task = _lease(db)
    q.release(db, task)
    back = db.tasks.find_one()
    assert (back["status"], back["attempts"]) == ("queued", 0)
