"""The services scheduler, nightly retention, drift limits, the batched worker tasks and the database privileges
file, on the local replica set (no models needed)."""
import json
import threading
from datetime import UTC, date, datetime, timedelta

import pytest
from bson import ObjectId

from screening import drift, privileges, retention, services_scheduler, versions
from screening import queue as q
from screening.handlers import Models, job_requirements_apply, version_reprocess

NOW = datetime.now(UTC)


@pytest.fixture
def setup(db):
    q.ensure_indexes(db)
    versions.bootstrap(db, "v1-off")
    return db


def _models():
    return Models(None, None, {})


def _lease(db, kind):
    return q.lease(db, [kind], "v1-off")


# services scheduler -------------------------------------------------------------------------------------------

def test_a_run_whose_task_died_is_marked_failed(setup):
    db = setup
    dead = db.tasks.insert_one({"kind": "allocation.run", "key": "a", "status": "dead"}).inserted_id
    live = db.tasks.insert_one({"kind": "allocation.run", "key": "b", "status": "running"}).inserted_id
    db.allocation_rounds.insert_many([{"status": "running", "task_id": dead},
                                      {"status": "running", "task_id": live}])
    assert services_scheduler.fail_abandoned_runs(db) == 1
    assert sorted(r["status"] for r in db.allocation_rounds.find()) == ["failed", "running"]


def _reprocessed(db, apps):
    db.pipeline_versions.update_one({"version": "v1-off"}, {"$set": {"reprocessed_at": NOW - timedelta(hours=1)}})
    job = db.jobs.insert_one({"status": "open"}).inserted_id
    out = []
    for status, req_version, current in apps:
        ev = db.match_evaluations.insert_one({"pipeline_version": "v1-off", "screen_revision": 2}).inserted_id
        out.append(db.applications.insert_one({
            "job_id": job, "status": "new", "screening_status": status, "screen_revision": 2,
            "requirements_version": req_version, "reprocess_version": "v1-off",
            "current_evaluation_id": ev if current else None}).inserted_id)
    return out


def test_exactly_one_fairness_run_once_rescreening_settles(setup):
    db = setup
    apps = _reprocessed(db, [("screened", 1, True), ("waiting", 0, False), ("cannot_screen", 1, False),
                             ("waiting", 1, False)])
    assert services_scheduler.create_fairness_runs(db) == []  # one application is still re-screening
    db.applications.update_one({"_id": apps[3]}, {"$set": {"current_evaluation_id": db.applications.find_one(
        {"_id": apps[0]})["current_evaluation_id"]}})
    db.applications.insert_one({"job_id": ObjectId(), "status": "new", "screening_status": "waiting"})  # applied later
    made = services_scheduler.create_fairness_runs(db)
    assert len(made) == 1 and services_scheduler.create_fairness_runs(db) == []
    run = db.audit_runs.find_one()
    assert run["kind"] == "fairness" and run["pipeline_version"] == "v1-off"
    assert db.tasks.find_one({"kind": "audit.run", "key": str(made[0])})["status"] == "queued"


# retention and drift ---------------------------------------------------------------------------------------------

def test_nightly_retention_removes_old_records_and_keeps_fresh_ones(setup):
    db = setup
    retention.ensure_indexes(db)
    db.match_evaluations.insert_many([{"application_id": i, "was_current": c, "created_at": t}
                                      for i, (c, t) in enumerate([(False, NOW - timedelta(days=2)), (False, NOW),
                                                                  (True, NOW - timedelta(days=400))])])
    db.pipeline_versions.insert_one({"version": "old", "active": False, "retired_at": NOW - timedelta(days=31)})
    db.term_resolutions.insert_many([{"key": "a", "pipeline_version": "old"},
                                     {"key": "b", "pipeline_version": "v1-off"}])
    db.llm_calls.insert_many([{"created_at": NOW - timedelta(days=91), "purpose": "resolution", "status": "ok",
                               "model": "m", "input_tokens": 10, "output_tokens": 2, "cost": 0.5},
                              {"created_at": NOW, "purpose": "resolution", "status": "ok", "model": "m"}])
    out = retention.nightly(db)
    assert out == {"evaluations": 1, "cache_rows": 1, "llm_calls": 1}
    assert db.match_evaluations.count_documents({}) == 2 and db.term_resolutions.count_documents({}) == 1
    (total,) = db.llm_monthly.find()
    assert total["calls"] == 1 and total["cost"] == 0.5


def test_drift_limits_and_a_breach(setup):
    db = setup
    for i in range(28):
        day = date(2027, 1, 1) + timedelta(days=i)
        db.drift_daily.insert_one({"day": day.isoformat(), "signals": {"empty_text_share": 0.02 + (i % 3) * 0.01}})
    limits = drift.fix_limits(db)
    lo, hi = limits["empty_text_share"]
    assert lo < 0.03 < hi
    day = date(2027, 3, 1)
    start = datetime(2027, 3, 1, 12, tzinfo=UTC)
    db.resumes.insert_many([{"created_at": start, "text_status": "empty"} for _ in range(9)]
                           + [{"created_at": start, "text_status": "done"}])
    assert "empty_text_share" in drift.record_day(db, day)


# batched worker tasks ------------------------------------------------------------------------------------------

def _apps(db, job, n, version=0):
    uid = ObjectId()
    db.users.insert_one({"_id": uid, "status": "active"})
    rid = db.resumes.insert_one({"user_id": uid, "deleted_at": None}).inserted_id
    return [db.applications.insert_one({"job_id": job, "candidate_user_id": uid, "resume_id": rid, "status": "new",
                                        "screening_status": "screened", "screen_revision": 1,
                                        "requirements_version": version}).inserted_id for _ in range(n)]


def test_requirements_apply_moves_open_applications_in_batches(setup, monkeypatch):
    db = setup
    monkeypatch.setattr("screening.handlers.BATCH", 3)
    job = db.jobs.insert_one({"status": "open", "requirements_version": 2}).inserted_id
    apps = _apps(db, job, 7, version=1)
    db.applications.update_one({"_id": apps[0]}, {"$set": {"status": "withdrawn"}})
    q.enqueue(db, "job.requirements_apply", f"{job}:2")
    task = _lease(db, "job.requirements_apply")
    assert job_requirements_apply(db, task, _models()) == "done"
    moved = list(db.applications.find({"requirements_version": 2}))
    assert len(moved) == 6 and all(a["screen_revision"] == 2 for a in moved)
    assert db.applications.find_one({"_id": apps[0]})["requirements_version"] == 1
    assert db.tasks.count_documents({"kind": "application.screen"}) == 6


def test_an_older_requirements_apply_ends_superseded(setup):
    db = setup
    job = db.jobs.insert_one({"status": "open", "requirements_version": 3}).inserted_id
    _apps(db, job, 2, version=1)
    q.enqueue(db, "job.requirements_apply", f"{job}:2")
    task = _lease(db, "job.requirements_apply")
    assert job_requirements_apply(db, task, _models()) == "superseded"
    assert db.applications.count_documents({"requirements_version": 1}) == 2


def test_reprocess_requeues_everything_then_stamps_the_version(setup):
    db = setup
    job = db.jobs.insert_one({"status": "open", "revision": 1, "requirements_version": 1}).inserted_id
    draft = db.jobs.insert_one({"status": "draft"}).inserted_id
    apps = _apps(db, job, 2, version=1)
    rid = db.applications.find_one({"_id": apps[0]})["resume_id"]
    dead = q.enqueue(db, "resume.extract", str(rid), user_id=db.resumes.find_one({"_id": rid})["user_id"],
                     resume_id=rid)
    db.tasks.update_one({"_id": dead["_id"]}, {"$set": {"status": "dead"}})
    q.enqueue(db, "version.reprocess", "v1-off")
    task = _lease(db, "version.reprocess")
    assert version_reprocess(db, task, _models()) == "done"
    assert db.tasks.find_one({"kind": "resume.extract", "key": str(rid)})["status"] == "queued"
    assert db.tasks.find_one({"kind": "job.process", "key": f"{draft}:0"})
    assert db.tasks.count_documents({"kind": "job.process"}) == 1  # the open job already has saved requirements
    for a in db.applications.find():
        assert a["reprocess_version"] == "v1-off" and a["screen_revision"] == 2 and a["screening_status"] == "waiting"
    assert db.pipeline_versions.find_one({"version": "v1-off"})["reprocessed_at"] is not None


def test_a_stop_request_ends_a_batched_task_at_a_batch_boundary(setup, monkeypatch):
    db = setup
    monkeypatch.setattr("screening.handlers.BATCH", 2)
    job = db.jobs.insert_one({"status": "open", "requirements_version": 2}).inserted_id
    _apps(db, job, 5, version=1)
    q.enqueue(db, "job.requirements_apply", f"{job}:2")
    task = _lease(db, "job.requirements_apply")
    m = _models()
    m.stopping = threading.Event()
    m.stopping.set()
    assert job_requirements_apply(db, task, m) == "released"
    t = db.tasks.find_one({"_id": task["_id"]})
    assert t["status"] == "queued" and t["attempts"] == 0 and t["progress"]["after"] is not None
    assert db.applications.count_documents({"requirements_version": 2}) == 2
    task = _lease(db, "job.requirements_apply")
    assert job_requirements_apply(db, task, _models()) == "done"
    assert db.applications.count_documents({"requirements_version": 2}) == 5


# database privileges ------------------------------------------------------------------------------------------

SCHEDULER = {("career_portal", "audit_runs"): {"find", "insert", "update"},
             ("career_portal", "tasks"): {"find", "insert", "update"},
             ("career_portal", "score_runs"): {"find", "update"},
             ("career_portal", "allocation_rounds"): {"find", "update"},
             **{("career_portal", c): {"find"} for c in ("applications", "jobs", "match_evaluations",
                                                         "pipeline_versions")}}
WORKER_WRITES = {"tasks", "extracted_skills", "profile_suggestions", "term_resolutions", "inference_cache",
                 "requirement_proposals", "match_evaluations", "llm_calls", "llm_monthly", "pipeline_versions",
                 "drift_daily", "drift_limits", "resumes", "applications", "users"}
WRITES = {"insert", "update", "remove", "createIndex", "createCollection", "dropCollection",
          "renameCollectionSameDB", "createSearchIndexes"}


def test_the_privileges_file_grants_only_what_each_component_needs():
    spec = privileges.spec()["users"]
    assert privileges.expected("services_scheduler") == SCHEDULER
    worker = privileges.expected("worker")
    assert {c for (_, c), acts in worker.items() if acts & WRITES} == WORKER_WRITES
    assert all(db == "career_portal" for db, _ in worker)
    for reader in ("knowledge_reader_staging", "knowledge_reader_production"):
        assert privileges.expected(reader) == {("knowledge", ""): {"find"}}
    writers = [u for u in spec if any(db == "knowledge" and acts & WRITES
                                      for (db, _), acts in privileges.expected(u).items())]
    assert writers == ["knowledge_loader"]


def test_the_file_check_fails_when_a_right_is_added(monkeypatch):
    spec = privileges.spec()
    spec["users"]["services_scheduler"]["privileges"][0]["actions"].append("remove")
    monkeypatch.setattr(privileges, "spec", lambda: spec)
    assert privileges.expected("services_scheduler") != SCHEDULER


@pytest.fixture
def auth_server():
    """A MongoDB with access control on (AUTH_MONGODB_URI, an admin connection); skipped when none is set."""
    import os

    from pymongo import MongoClient
    uri = os.environ.get("AUTH_MONGODB_URI")
    if not uri:
        pytest.skip("AUTH_MONGODB_URI not set")
    return MongoClient(uri, serverSelectionTimeoutMS=3000)


def test_each_user_has_exactly_its_roles_rights_and_writes_outside_them_are_refused(auth_server):
    import secrets
    from urllib.parse import quote_plus

    from pymongo import MongoClient
    from pymongo.errors import OperationFailure
    admin = auth_server
    privileges.ensure_roles(admin)
    host = admin.address
    for user in privileges.spec()["users"]:
        name, password = f"t_{user}_{secrets.token_hex(4)}", secrets.token_urlsafe(16)
        admin.admin.command("createUser", name, pwd=password, roles=[{"role": privileges.role_name(user),
                                                                       "db": "admin"}])
        try:
            client = MongoClient(f"mongodb://{quote_plus(name)}:{quote_plus(password)}@{host[0]}:{host[1]}/"
                                 "?authSource=admin&directConnection=true", serverSelectionTimeoutMS=3000)
            assert privileges.reported(client) == privileges.expected(user), user
            outside = client["career_portal"]["not_granted"]
            with pytest.raises(OperationFailure):
                outside.update_one({"_id": "none"}, {"$set": {"x": 1}})
            with pytest.raises(OperationFailure):
                outside.delete_one({"_id": "none"})
        finally:
            admin.admin.command("dropUser", name)


def test_privileges_file_is_valid_json():
    json.loads(privileges.FILE.read_text())
