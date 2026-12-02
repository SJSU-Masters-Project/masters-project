"""Unit tests for screening worker atomic claim, lease fencing, heartbeat, and terminal states."""

from datetime import timedelta
from types import SimpleNamespace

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


def test_lease_renewal_is_fenced_and_preserves_progress(monkeypatch):
    import services.screening_worker.storage as storage_module

    db = FakeScreeningDB()
    run_id, _, _, _ = _seed_pair_and_run(db)
    storage = ScreeningStorage(db)
    run = storage.claim_next_run()
    progress = {"stage": "U", "detail": "Resolving terms"}
    storage.update_progress(run_id, run["claim_token"], progress)
    before = db.screening_runs.find_one({"_id": run_id})
    monkeypatch.setattr(
        storage_module, "utcnow", lambda: before["updated_at"] + timedelta(seconds=20)
    )

    assert not storage.renew_lease(run_id, "wrong-token")
    assert storage.renew_lease(run_id, run["claim_token"])
    after = db.screening_runs.find_one({"_id": run_id})
    assert after["lease_until"] > before["lease_until"]
    assert after["progress"] == progress
    assert storage.mark_terminal(run_id, run["claim_token"], status="failed")
    assert not storage.renew_lease(run_id, run["claim_token"])


def test_busy_heartbeat_renews_run_lease_without_stage_progress(monkeypatch):
    import services.screening_worker.runner as runner_module
    import services.screening_worker.storage as storage_module

    # Drive one background tick deterministically while the synthetic engine is
    # inside a long stage; no wall-clock sleep or model inference is involved.
    targets = []

    class OneTickEvent:
        def __init__(self):
            self.flag = False
            self.waits = 0

        def set(self):
            self.flag = True

        def is_set(self):
            return self.flag

        def wait(self, _timeout):
            self.waits += 1
            return self.flag or self.waits > 1

    class ManualThread:
        def __init__(self, *, target, daemon):
            targets.append(target)

        def start(self):
            pass

        def join(self, timeout):
            pass

    monkeypatch.setattr(
        runner_module, "threading", SimpleNamespace(Event=OneTickEvent, Thread=ManualThread)
    )
    clock = [utcnow()]
    start = clock[0]
    monkeypatch.setattr(storage_module, "utcnow", lambda: clock[0])
    db = FakeScreeningDB()
    run_id, _, _, _ = _seed_pair_and_run(db)
    storage = ScreeningStorage(db)
    caps = {"worker_status": "ready", "stages": {"B": {"status": "ready"}}}

    class SyntheticLongStage:
        progress_callback = None

        def preflight(self):
            return caps

        def screen_pair(self, *_args, **_kwargs):
            clock[0] = start + timedelta(seconds=800)
            targets[0]()
            clock[0] = start + timedelta(seconds=901)
            assert storage.expire_stale_leases() == 0
            return {
                "configurations": {c: {"status": "unscorable"} for c in ("B", "BU", "BT", "BTU")},
                "stages": {},
            }

    result = ScreeningWorker(
        storage, ScreeningConfig(), engine=SyntheticLongStage()
    ).process_next_run()
    assert result["status"] == "done"
    assert db.screening_runs.find_one({"_id": run_id})["status"] == "done"


def test_lost_progress_fence_aborts_before_next_expensive_call(monkeypatch):
    db = FakeScreeningDB()
    run_id, _, _, _ = _seed_pair_and_run(db)
    storage = ScreeningStorage(db)
    calls = []

    def lost_fence(*_args, **_kwargs):
        # A second worker reaps this claim before this worker's next call.
        db.screening_runs.update_one(
            {"_id": run_id}, {"$set": {"lease_until": utcnow() - timedelta(seconds=1)}}
        )
        assert storage.expire_stale_leases() == 1
        return False

    monkeypatch.setattr(storage, "update_progress", lost_fence)

    class SyntheticAgentStage:
        progress_callback = None

        def preflight(self):
            return {"worker_status": "ready", "stages": {"B": {"status": "ready"}}}

        def screen_pair(self, *_args, **_kwargs):
            self.progress_callback({"stage": "U", "detail": "Before agent call"})
            calls.append("expensive-agent-call")
            return {
                "configurations": {c: {"status": "unscorable"} for c in ("B", "BU", "BT", "BTU")},
                "stages": {},
            }

    result = ScreeningWorker(
        storage, ScreeningConfig(), engine=SyntheticAgentStage()
    ).process_next_run()
    assert result["status"] == "lease_lost"
    assert calls == []
    saved = db.screening_runs.find_one({"_id": run_id})
    assert saved["result"] is None
    assert saved["status"] == "failed"
    assert saved["error"]["code"] == "worker_lease_expired"
