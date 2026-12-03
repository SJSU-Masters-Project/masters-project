"""Resume and account purges with legal holds, and the orphan sweep, on the local replica set."""
import os
from datetime import UTC, datetime, timedelta

import pytest
from bson import ObjectId

from screening import purge, versions
from screening import queue as q


@pytest.fixture
def setup(db, tmp_path):
    q.ensure_indexes(db)
    versions.bootstrap(db, "v1-off")
    uid, rid = ObjectId(), ObjectId()
    db.users.insert_one({"_id": uid, "status": "active", "auth": {"provider": "clerk", "subject": "user_1"}})
    key = f"resumes/{uid}/{rid}.pdf"
    (tmp_path / key).parent.mkdir(parents=True)
    (tmp_path / key).write_bytes(b"%PDF-1.4 x")
    db.resumes.insert_one({"_id": rid, "user_id": uid, "deleted_at": None, "text": "Resume text",
                           "filename": "cv.pdf", "storage": {"backend": "local", "key": key}})
    aid = db.applications.insert_one({"candidate_user_id": uid, "resume_id": rid, "job_id": ObjectId(),
                                      "status": "new", "status_history": [{"status": "new", "by": uid}]}
                                     ).inserted_id
    db.extracted_skills.insert_one({"entity_id": rid, "skills": []})
    db.profile_suggestions.insert_one({"resume_id": rid, "user_id": uid})
    db.inference_cache.insert_one({"key": "i", "resume_id": rid, "user_id": uid})
    db.term_resolutions.insert_many([{"key": "only", "resume_ids": [rid], "user_ids": [uid]},
                                     {"key": "shared", "resume_ids": [rid, ObjectId()], "user_ids": [uid]}])
    db.match_evaluations.insert_one({"application_id": aid, "resume_id": rid, "candidate_user_id": uid,
                                     "requirements": [{"route": "linked", "evidence": {"span": "x", "sentence": "s"}},
                                                      {"route": "inferred", "evidence": {"quote": "q",
                                                                                         "relation": "sibling"}}]})
    storage = purge.Storage(local_root=str(tmp_path))
    return db, uid, rid, aid, storage, tmp_path / key


def _delete_resume(db, rid, uid, minutes_ago=3):
    db.resumes.update_one({"_id": rid}, {"$set": {"deleted_at": datetime.now(UTC) - timedelta(minutes=minutes_ago)}})
    return q.enqueue(db, "resume.purge", str(rid), user_id=uid, resume_id=rid)


def _run(db, storage, clerk=None):
    assert purge.run_one(db, storage, clerk)
    return db.tasks.find_one({"kind": {"$in": list(q.PURGE_KINDS)}})


def test_a_resume_purge_waits_for_running_work_then_deletes_everything_derived(setup):
    db, uid, rid, aid, storage, path = setup
    _delete_resume(db, rid, uid)
    db.tasks.insert_many([{"kind": "resume.resolve", "key": "r", "resume_id": rid, "status": "running"},
                          {"kind": "application.screen", "key": "s", "resume_id": rid, "status": "queued"}])
    t = _run(db, storage)
    assert t["status"] == "queued" and t["attempts"] == 0 and "running" in t["last_error"]
    assert db.tasks.find_one({"key": "s"})["status"] == "cancelled" and path.exists()
    db.tasks.update_one({"key": "r"}, {"$set": {"status": "done"}})
    db.tasks.update_one({"_id": t["_id"]}, {"$set": {"run_after": q.now()}})
    t = _run(db, storage)
    assert t["status"] == "done" and t["outcome"] == "purged"
    assert not path.exists()
    for coll in ("extracted_skills", "profile_suggestions", "inference_cache"):
        assert db[coll].count_documents({}) == 0, coll
    assert [r["key"] for r in db.term_resolutions.find()] == ["shared"]
    r = db.resumes.find_one({"_id": rid})
    assert r["text"] is None and r["filename"] is None
    ev = db.match_evaluations.find_one()
    assert ev["requirements"][0]["evidence"] == {} and ev["requirements"][1]["evidence"] == {"relation": "sibling"}


def test_a_purge_starts_two_minutes_after_the_deletion(setup):
    db, uid, rid, _, storage, path = setup
    _delete_resume(db, rid, uid, minutes_ago=0)
    t = _run(db, storage)
    assert t["status"] == "queued" and path.exists() and t["run_after"] > q.now()


def test_a_legal_hold_stops_the_purge_until_released(setup):
    db, uid, rid, aid, storage, path = setup
    _delete_resume(db, rid, uid)
    hold = db.legal_holds.insert_one({"scope": "application", "target_id": aid, "user_id": uid,
                                      "released_at": None}).inserted_id
    t = _run(db, storage)
    assert t["status"] == "queued" and "hold" in t["last_error"] and t["run_after"] > q.now() + timedelta(hours=23)
    assert path.exists() and db.extracted_skills.count_documents({}) == 1
    db.legal_holds.update_one({"_id": hold}, {"$set": {"released_at": q.now()}})
    db.tasks.update_one({"_id": t["_id"]}, {"$set": {"run_after": q.now()}})
    assert _run(db, storage)["outcome"] == "purged" and not path.exists()


def test_a_hold_placed_during_a_purge_stops_its_next_deletion(setup):
    db, uid, rid, _, storage, _ = setup
    _delete_resume(db, rid, uid)
    task = q.lease(db, list(q.PURGE_KINDS))
    db.legal_holds.insert_one({"scope": "user", "target_id": uid, "user_id": uid, "released_at": None})
    with pytest.raises(purge.Waiting, match="hold"):
        purge._fenced(db, task, uid, rid, lambda s: db.extracted_skills.delete_many({}, session=s))
    assert db.extracted_skills.count_documents({}) == 1


def test_a_user_purge_pseudonymises_decision_records_and_removes_the_account(setup):
    db, uid, rid, aid, storage, path = setup
    db.users.update_one({"_id": uid}, {"$set": {"status": "deleting",
                                                 "deleting_at": datetime.now(UTC) - timedelta(minutes=5)}})
    db.profiles.insert_one({"user_id": uid})
    db.skill_corrections.insert_one({"user_id": uid, "esco_uri": "x"})
    db.score_runs.insert_one({"started_at": datetime.now(UTC) - timedelta(hours=1), "status": "running"})
    q.enqueue(db, "user.purge", str(uid), user_id=uid)
    deleted = []
    t = _run(db, storage, clerk=deleted.append)
    assert t["status"] == "queued" and "score_runs" in t["last_error"]
    db.score_runs.update_many({}, {"$set": {"status": "done"}})
    db.tasks.update_one({"_id": t["_id"]}, {"$set": {"run_after": q.now()}})
    t = _run(db, storage, clerk=deleted.append)
    assert t["outcome"] == "purged", t.get("last_error")
    assert db.users.count_documents({"_id": uid}) == 0 and deleted and not path.exists()
    app = db.applications.find_one({"_id": aid})
    token = app["candidate_user_id"]
    assert isinstance(token, str) and token.startswith("u_") and app["status_history"][0]["by"] == token
    assert db.match_evaluations.find_one()["candidate_user_id"] == token
    for coll in ("profiles", "skill_corrections", "resumes", "extracted_skills"):
        assert db[coll].count_documents({}) == 0, coll
    assert db.deleted_subjects.find_one({"subject": "user_1"})


def test_the_orphan_sweep_removes_stray_files_only(setup):
    db, uid, rid, _, storage, path = setup
    stray = path.parent / "stray.pdf"
    stray.write_bytes(b"x")
    old = (datetime.now(UTC) - timedelta(days=2)).timestamp()
    os.utime(stray, (old, old))
    os.utime(path, (old, old))
    fresh = path.parent / "fresh.pdf"
    fresh.write_bytes(b"x")
    assert purge.orphan_sweep(db, storage) == 1
    assert not stray.exists() and path.exists() and fresh.exists()
