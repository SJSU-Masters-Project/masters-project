"""Unit tests for worker run lifecycle, revisions, failures, and idempotency."""

import pytest
from bson import ObjectId

from services.matching_worker.config import WorkerConfig
from services.matching_worker.contract import (
    DEFAULT_MODEL,
    SCHEMA_VERSION,
    build_candidate_source,
    job_pool_revision,
    model_metadata,
)
from services.matching_worker.runner import MatchingWorker
from services.matching_worker.storage import MatchingStorage, utcnow
from services.matching_worker.tests.fakes import FakeDatabase


class DeterministicStubScorer:
    """Fast deterministic scorer for unit tests (never used in live/demo runs)."""

    model_key = DEFAULT_MODEL

    def __init__(self, score_map: dict[str, float]):
        self.score_map = score_map
        self.calls = 0

    @property
    def metadata(self) -> dict:
        return model_metadata(self.model_key)

    def score_jobs(self, candidate_text: str, job_texts: list[str]) -> list[float]:
        self.calls += 1
        return [self.score_map.get(t, 0.1) for t in job_texts]


def _seed_candidate(
    db: FakeDatabase, *, resume_text="Built Python and SQL APIs.", text_status="done"
):
    uid = ObjectId()
    pid = ObjectId()
    rid = ObjectId()
    profile = {
        "_id": pid,
        "user_id": uid,
        "career": {
            "headline": "Backend Developer",
            "skills": ["Python", "Docker"],
            "resumeId": str(rid),
        },
        "sections": [],
    }
    resume = {
        "_id": rid,
        "user_id": uid,
        "text_status": text_status,
        "text": resume_text,
        "deleted_at": None,
    }
    db.profiles.insert_one(profile)
    db.resumes.insert_one(resume)
    return uid, profile, resume


def _insert_run(
    db: FakeDatabase, uid: ObjectId, candidate_revision: str, model: str = DEFAULT_MODEL
):
    run_id = ObjectId()
    doc = {
        "_id": run_id,
        "schema_version": SCHEMA_VERSION,
        "candidate_user_id": uid,
        "requested_by": uid,
        "model": model,
        "model_metadata": model_metadata(DEFAULT_MODEL) if model == DEFAULT_MODEL else None,
        "config": {},
        "status": "requested",
        "candidate_revision": candidate_revision,
        "job_pool_revision": None,
        "created_at": utcnow(),
        "started_at": None,
        "finished_at": None,
        "result_count": 0,
        "error": None,
    }
    db.score_runs.insert_one(doc)
    return run_id


def test_worker_does_not_claim_an_unrelated_requested_run():
    db = FakeDatabase()
    uid, profile, resume = _seed_candidate(db)
    foreign_id = ObjectId()
    db.score_runs.insert_one(
        {
            "_id": foreign_id,
            "candidate_user_id": uid,
            "model": DEFAULT_MODEL,
            "status": "requested",
            "created_at": utcnow(),
            "schema_version": "other.v1",
        }
    )
    own_id = _insert_run(db, uid, build_candidate_source(profile, resume)["revision"])
    worker = MatchingWorker(
        MatchingStorage(db),
        WorkerConfig(),
        {DEFAULT_MODEL: DeterministicStubScorer({})},
    )
    result = worker.process_next_run()
    assert result["run_id"] == str(own_id)
    assert db.score_runs.find_one({"_id": foreign_id})["status"] == "requested"


def test_happy_path_lifecycle_ranking_and_closed_job_exclusion():
    db = FakeDatabase()
    uid, profile, resume = _seed_candidate(db)
    cand_src = build_candidate_source(profile, resume)

    j_a = {
        "_id": ObjectId("000000000000000000000101"),
        "title": "Job A",
        "description": "Python backend role",
        "status": "open",
        "skills": [{"name": "Python", "required": True}],
    }
    j_b = {
        "_id": ObjectId("000000000000000000000102"),
        "title": "Job B (tie)",
        "description": "Docker ops role",
        "status": "open",
        "skills": [{"name": "Docker", "required": True}],
    }
    j_c = {
        "_id": ObjectId("000000000000000000000103"),
        "title": "Job C (top)",
        "description": "Senior Python SQL role",
        "status": "open",
        "skills": [
            {"name": "Python", "required": True},
            {"name": "Go", "required": True},
        ],
    }
    j_closed = {
        "_id": ObjectId("000000000000000000000104"),
        "title": "Closed job",
        "description": "Should never be scored",
        "status": "closed",
        "skills": [{"name": "Python", "required": True}],
    }
    for j in (j_a, j_b, j_c, j_closed):
        db.jobs.insert_one(j)

    run_id = _insert_run(db, uid, cand_src["revision"])
    scorer = DeterministicStubScorer(
        {
            "Python backend role": 0.5,
            "Docker ops role": 0.5,
            "Senior Python SQL role": 0.9,
        }
    )
    worker = MatchingWorker(MatchingStorage(db), WorkerConfig(), scorers={DEFAULT_MODEL: scorer})

    result = worker.process_next_run()
    assert result["status"] == "done"
    assert result["result_count"] == 3
    assert result["job_pool_revision"] == job_pool_revision([j_a, j_b, j_c, j_closed])

    # Second call finds nothing to claim
    assert worker.process_next_run() is None

    run_doc = db.score_runs.find_one({"_id": run_id})
    assert run_doc["status"] == "done"
    assert run_doc["result_count"] == 3
    assert run_doc["started_at"] is not None
    assert run_doc["finished_at"] is not None
    assert run_doc["error"] is None

    scores = sorted(db.match_scores.find({"run_id": run_id}), key=lambda s: s["rank_for_candidate"])
    assert [str(s["job_id"]) for s in scores] == [
        str(j_c["_id"]),
        str(j_a["_id"]),  # tie broken by string job_id ascending
        str(j_b["_id"]),
    ]
    assert [s["rank_for_candidate"] for s in scores] == [1, 2, 3]

    exps = db.explanations.find({"run_id": run_id})
    assert len(exps) == 3
    exp_c = next(e for e in exps if e["job_id"] == j_c["_id"])
    assert exp_c["matched_skills"] == ["Python"]
    assert exp_c["not_evidenced_skills"] == ["Go"]
    assert exp_c["evidence_kind"] == "document_evidence"
    assert exp_c["attribution_method"] == "not_computed"


def test_fails_when_candidate_source_changed_after_request():
    db = FakeDatabase()
    uid, profile, resume = _seed_candidate(db)
    old_rev = build_candidate_source(profile, resume)["revision"]
    run_id = _insert_run(db, uid, old_rev)

    # Mutate resume text before worker claims run
    db.resumes.update_one(
        {"_id": resume["_id"]},
        {"$set": {"text": "Updated resume text with Rust."}},
    )

    worker = MatchingWorker(
        MatchingStorage(db),
        WorkerConfig(),
        scorers={DEFAULT_MODEL: DeterministicStubScorer({})},
    )
    res = worker.process_next_run()
    assert res["status"] == "failed"
    assert res["error_code"] == "input_changed"

    run_doc = db.score_runs.find_one({"_id": run_id})
    assert run_doc["status"] == "failed"
    assert run_doc["error"]["code"] == "input_changed"
    assert db.match_scores.find({"run_id": run_id}) == []
    assert db.explanations.find({"run_id": run_id}) == []


def test_fails_cleanly_on_unready_primary_resume():
    db = FakeDatabase()
    uid, profile, _ = _seed_candidate(db, resume_text="", text_status="failed")
    run_id = _insert_run(db, uid, "stale-rev")

    worker = MatchingWorker(
        MatchingStorage(db),
        WorkerConfig(),
        scorers={DEFAULT_MODEL: DeterministicStubScorer({})},
    )
    res = worker.process_next_run()
    assert res["status"] == "failed"
    assert res["error_code"] == "primary_resume_not_ready"

    run_doc = db.score_runs.find_one({"_id": run_id})
    assert run_doc["status"] == "failed"
    assert run_doc["error"]["code"] == "primary_resume_not_ready"


def test_unknown_model_fails_without_minilm_fallback():
    db = FakeDatabase()
    uid, profile, resume = _seed_candidate(db)
    cand_src = build_candidate_source(profile, resume)
    run_id = _insert_run(db, uid, cand_src["revision"], model="gnn_residual_v1")

    scorer = DeterministicStubScorer({})
    worker = MatchingWorker(MatchingStorage(db), WorkerConfig(), scorers={DEFAULT_MODEL: scorer})
    res = worker.process_next_run()
    assert res["status"] == "failed"
    assert res["error_code"] == "model_unavailable"
    assert scorer.calls == 0

    run_doc = db.score_runs.find_one({"_id": run_id})
    assert run_doc["status"] == "failed"
    assert run_doc["error"]["code"] == "model_unavailable"


def test_empty_open_job_pool_completes_done_with_zero_results():
    db = FakeDatabase()
    uid, profile, resume = _seed_candidate(db)
    cand_src = build_candidate_source(profile, resume)
    run_id = _insert_run(db, uid, cand_src["revision"])

    worker = MatchingWorker(
        MatchingStorage(db),
        WorkerConfig(),
        scorers={DEFAULT_MODEL: DeterministicStubScorer({})},
    )
    res = worker.process_next_run()
    assert res["status"] == "done"
    assert res["result_count"] == 0
    assert db.score_runs.find_one({"_id": run_id})["status"] == "done"


def test_duplicate_replay_is_idempotent():
    db = FakeDatabase()
    uid, profile, resume = _seed_candidate(db)
    cand_src = build_candidate_source(profile, resume)
    db.jobs.insert_one(
        {
            "_id": ObjectId(),
            "title": "Python Dev",
            "description": "Python APIs",
            "status": "open",
            "skills": [{"name": "Python", "required": True}],
        }
    )
    run_id = _insert_run(db, uid, cand_src["revision"])
    worker = MatchingWorker(
        MatchingStorage(db),
        WorkerConfig(),
        scorers={DEFAULT_MODEL: DeterministicStubScorer({"Python APIs": 0.75})},
    )
    res1 = worker.process_next_run()
    assert res1["status"] == "done"

    # Simulate an abnormal replay of the exact same run document
    run_doc = db.score_runs.find_one({"_id": run_id})
    db.score_runs.update_one({"_id": run_id}, {"$set": {"status": "running"}})
    res2 = worker._execute_claimed_run(run_doc)
    assert res2["status"] == "done"

    # No duplicate match_scores or explanations written
    assert len(db.match_scores.find({"run_id": run_id})) == 1
    assert len(db.explanations.find({"run_id": run_id})) == 1


@pytest.mark.parametrize("lookup", ["get_candidate_profile", "get_owned_active_resume"])
def test_candidate_lookup_storage_error_finishes_failed_without_inference(monkeypatch, lookup):
    db = FakeDatabase()
    uid, profile, resume = _seed_candidate(db)
    run_id = _insert_run(db, uid, build_candidate_source(profile, resume)["revision"])
    storage = MatchingStorage(db)
    scorer = DeterministicStubScorer({})

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("private-database-error-sentinel")

    monkeypatch.setattr(storage, lookup, unavailable)
    worker = MatchingWorker(storage, WorkerConfig(), scorers={DEFAULT_MODEL: scorer})

    result = worker.process_next_run()

    assert result["status"] == "failed"
    saved = db.score_runs.find_one({"_id": run_id})
    assert saved["status"] == "failed"
    assert saved["finished_at"] is not None
    assert "private-database-error-sentinel" not in str(saved["error"])
    assert scorer.calls == 0
    assert db.match_scores.find({"run_id": run_id}) == []
    assert db.explanations.find({"run_id": run_id}) == []
    assert worker.process_next_run() is None


@pytest.mark.parametrize("publication_failure", ["exception", "not_updated"])
def test_done_publication_failure_does_not_report_success_or_leave_active_run(
    monkeypatch, publication_failure
):
    db = FakeDatabase()
    uid, profile, resume = _seed_candidate(db)
    run_id = _insert_run(db, uid, build_candidate_source(profile, resume)["revision"])
    storage = MatchingStorage(db)

    def cannot_publish(*_args, **_kwargs):
        if publication_failure == "exception":
            raise RuntimeError("private-publication-error-sentinel")
        return False

    monkeypatch.setattr(storage, "mark_run_done", cannot_publish)
    worker = MatchingWorker(
        storage, WorkerConfig(), scorers={DEFAULT_MODEL: DeterministicStubScorer({})}
    )

    result = worker.process_next_run()

    assert result["status"] == "failed"
    saved = db.score_runs.find_one({"_id": run_id})
    assert saved["status"] == "failed"
    assert saved["finished_at"] is not None
    assert "private-publication-error-sentinel" not in str(saved["error"])
    assert worker.process_next_run() is None
