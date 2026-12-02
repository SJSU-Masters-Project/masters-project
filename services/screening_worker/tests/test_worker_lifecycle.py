"""Unit tests for screening worker atomic claim, lease fencing, heartbeat, and terminal states."""

from datetime import timedelta

from bson import ObjectId

from services.screening_worker.config import ScreeningConfig
from services.screening_worker.contract import (
    SCHEMA_VERSION,
    build_candidate_source,
    build_job_source,
)
from services.screening_worker.engine import LiveScreeningEngine
from services.screening_worker.runner import ScreeningWorker
from services.screening_worker.storage import ScreeningStorage, utcnow
from services.screening_worker.tests.fakes import FakeScreeningDB
from services.screening_worker.tests.test_engine_synthetic import (
    SyntheticExtractor,
    SyntheticLinker,
    _synthetic_graph,
)


def _seed_pair_and_run(db: FakeScreeningDB, *, status: str = "requested"):
    uid, pid, rid, jid = ObjectId(), ObjectId(), ObjectId(), ObjectId()
    profile = {
        "_id": pid,
        "user_id": uid,
        "career": {"headline": "Engineer", "skills": ["Python"], "resumeId": str(rid)},
        "sections": [],
    }
    resume = {
        "_id": rid,
        "user_id": uid,
        "text_status": "done",
        "text": "Experienced in Python and LibSQLTool.",
        "deleted_at": None,
    }
    job = {
        "_id": jid,
        "title": "Backend Engineer",
        "description": "Requirements:\nPython and SQL.",
        "status": "open",
        "skills": [],
    }
    db.profiles.insert_one(profile)
    db.resumes.insert_one(resume)
    db.jobs.insert_one(job)

    cand_src = build_candidate_source(profile, resume)
    job_src = build_job_source(job)
    run_id = ObjectId()
    db.screening_runs.insert_one(
        {
            "_id": run_id,
            "schema_version": SCHEMA_VERSION,
            "candidate_user_id": uid,
            "job_id": jid,
            "requested_by": uid,
            "execution_mode": "live",
            "candidate_revision": cand_src["revision"],
            "job_revision": job_src["revision"],
            "status": status,
            "created_at": utcnow(),
            "started_at": None,
            "finished_at": None,
            "updated_at": utcnow(),
            "progress": None,
            "result": None,
            "error": None,
            "lease_until": None,
            "claim_token": None,
        }
    )
    return run_id, uid, rid, jid


def test_worker_publishes_partial_and_heartbeat_when_ut_unavailable():
    db = FakeScreeningDB()
    run_id, _, _, _ = _seed_pair_and_run(db)
    engine = LiveScreeningEngine(
        ScreeningConfig(),
        extractor=SyntheticExtractor(["Python", "SQL", "LibSQLTool"]),
        linker=SyntheticLinker(
            {"Python": ("s:py", 0.95), "SQL": ("s:sql", 0.95), "LibSQLTool": (None, 0.2)}, {}
        ),
        esco_graph=_synthetic_graph(),
        llm_client=None,
        knowledge_search=None,
    )
    worker = ScreeningWorker(ScreeningStorage(db), ScreeningConfig(), engine=engine)
    out = worker.process_next_run()
    assert out["status"] == "partial"

    doc = db.screening_runs.find_one({"_id": run_id})
    assert doc["status"] == "partial"
    assert doc["claim_token"] is None
    assert doc["lease_until"] is None
    assert doc["result"]["configurations"]["B"]["status"] == "ready"
    assert doc["result"]["configurations"]["BU"]["status"] == "unavailable"

    hb = db.screening_runtime.find_one({"_id": "default"})
    assert hb["worker_status"] == "partial"
    assert hb["stages"]["B"]["status"] == "ready"
    assert hb["stages"]["U"]["status"] == "unavailable"


def test_worker_expires_stale_lease_and_enforces_fencing_token():
    db = FakeScreeningDB()
    storage = ScreeningStorage(db)
    run_id, _, _, _ = _seed_pair_and_run(db, status="running")
    db.screening_runs.update_one(
        {"_id": run_id},
        {"$set": {"claim_token": "tok-old", "lease_until": utcnow() - timedelta(seconds=10)}},
    )
    # Wrong fencing token cannot write terminal result
    assert storage.mark_terminal(run_id, "wrong-token", status="done", result={}) is False
    # Expired lease recovery transitions it to failed/worker_lease_expired
    assert storage.expire_stale_leases() == 1
    doc = db.screening_runs.find_one({"_id": run_id})
    assert doc["status"] == "failed"
    assert doc["error"]["code"] == "worker_lease_expired"


def test_worker_fails_input_changed_when_resume_edited_before_claim():
    db = FakeScreeningDB()
    run_id, _, rid, _ = _seed_pair_and_run(db)
    db.resumes.update_one({"_id": rid}, {"$set": {"text": "Edited resume text after request."}})
    engine = LiveScreeningEngine(
        ScreeningConfig(),
        extractor=SyntheticExtractor(["Python"]),
        linker=SyntheticLinker({"Python": ("s:py", 0.95)}, {}),
        esco_graph=_synthetic_graph(),
    )
    worker = ScreeningWorker(ScreeningStorage(db), ScreeningConfig(), engine=engine)
    out = worker.process_next_run()
    assert out["status"] == "failed"
    assert out["error_code"] == "input_changed"
    doc = db.screening_runs.find_one({"_id": run_id})
    assert doc["status"] == "failed"
    assert doc["result"] is None
