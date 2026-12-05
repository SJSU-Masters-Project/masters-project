"""Tests for Screening v1 candidate API endpoints, authorization, freshness, and OpenAPI.

Uses real temporary ``careers_screening_qa_*`` MongoDB databases and explicitly
synthetic structural fixtures; live LLM/B/U/T execution is owned by the isolated worker.
"""

import copy
from datetime import timedelta
from uuid import uuid4

import pytest
from api.matching_contract import build_candidate_source, build_job_source
from api.mongo import get_database
from api.screening_contract import SCHEMA_VERSION, configuration_result
from api.timeutils import utcnow
from bson import ObjectId
from django.conf import settings
from django.core.management import call_command
from django.test import override_settings
from pymongo import IndexModel
from tests.clerk_fixtures import clerk_env, make_token
from tests.conftest import as_user

CANDIDATE_A = "screen-a@example.com"
CANDIDATE_B = "screen-b@example.com"


@pytest.fixture(scope="module")
def screening_qa_db():
    """Create and tear down an isolated ``careers_screening_qa_*`` database."""
    prev_db = settings.MONGODB_DATABASE
    qa_name = f"careers_screening_qa_{uuid4().hex[:8]}"
    settings.MONGODB_DATABASE = qa_name
    get_database.cache_clear()

    qa_db = get_database()
    call_command("ensure_indexes")
    # Ensure the coordinator-defined screening_runs indexes exist in this branch DB too.
    qa_db.screening_runs.create_indexes(
        [
            IndexModel(
                [("candidate_user_id", 1), ("job_id", 1)],
                unique=True,
                partialFilterExpression={"status": {"$in": ["requested", "running"]}},
                name="screening_active_candidate_job",
            ),
            IndexModel(
                [("candidate_user_id", 1), ("job_id", 1), ("created_at", -1)],
                name="screening_candidate_history",
            ),
        ]
    )
    yield qa_db

    qa_db.client.drop_database(qa_name)
    settings.MONGODB_DATABASE = prev_db
    get_database.cache_clear()


@pytest.fixture
def db(screening_qa_db):
    for name in screening_qa_db.list_collection_names():
        screening_qa_db[name].delete_many({})
    return screening_qa_db


@pytest.fixture(autouse=True)
def _screening_urls(db):
    with override_settings(ROOT_URLCONF="tests.urls_screening_test"):
        yield


def _ensure_user(api, email: str, role: str) -> ObjectId:
    as_user(api, email, role)
    resp = api.get("/api/v1/me")
    assert resp.status_code == 200
    return ObjectId(resp.json()["id"])


def _seed_profile_and_resume(
    db,
    user_id: ObjectId,
    *,
    resume_text: str = "🙂 Built Python and SQL microservices.",
    resume_status: str = "done",
    link_resume: bool = True,
    headline: str = "Backend Engineer",
    skills: list[str] | None = None,
):
    now = utcnow()
    resume_id = None
    if link_resume:
        resume_id = ObjectId()
        db.resumes.insert_one(
            {
                "_id": resume_id,
                "user_id": user_id,
                "filename": "resume.pdf",
                "content_type": "application/pdf",
                "size_bytes": len(resume_text.encode("utf-8")),
                "sha256": "0" * 64,
                "storage": {"backend": "local", "key": f"resumes/{user_id}/{resume_id}.pdf"},
                "text": resume_text,
                "text_status": resume_status,
                "text_chars": len(resume_text),
                "created_at": now,
                "deleted_at": None,
            }
        )

    career = {
        "headline": headline,
        "skills": ["Python", "SQL"] if skills is None else skills,
    }
    if resume_id is not None:
        career["resumeId"] = str(resume_id)

    profile_doc = {
        "_id": ObjectId(),
        "user_id": user_id,
        "visibility": "private",
        "personal": {"fullName": "Candidate One", "email": "cand@example.com"},
        "academic": [],
        "certifications": [],
        "achievements": [],
        "career": career,
        "jobPreferences": {"targetRoles": [], "employmentTypes": [], "workModes": []},
        "sections": [],
        "education": None,
        "created_at": now,
        "updated_at": now,
    }
    db.profiles.insert_one(profile_doc)
    resume_doc = db.resumes.find_one({"_id": resume_id}) if resume_id else None
    return profile_doc, resume_doc


def _seed_job(
    db,
    *,
    title: str = "Python SQL Engineer",
    description: str = "Need Python and SQL experience for backend APIs.",
    status: str = "open",
    skills: list[dict] | None = None,
):
    now = utcnow()
    doc = {
        "_id": ObjectId(),
        "company_id": ObjectId(),
        "company_name": "Acme Corp",
        "title": title,
        "description": description,
        "location": "San Jose",
        "work_mode": "remote",
        "employment_type": "full_time",
        "skills": (
            [{"name": "Python", "required": True}, {"name": "SQL", "required": True}]
            if skills is None
            else skills
        ),
        "openings": 1,
        "status": status,
        "published_at": now if status in ("open", "closed") else None,
        "closed_at": now if status == "closed" else None,
        "created_by": ObjectId(),
        "created_at": now,
        "updated_at": now,
    }
    db.jobs.insert_one(doc)
    return doc


def _quote(source: dict, term: str) -> dict:
    start = source["text"].index(term)
    return {
        "source_kind": source["kind"],
        "source_id": source["source_id"],
        "text_sha256": source["text_sha256"],
        "quote": term,
        "start": start,
        "end": start + len(term),
    }


def _build_live_result(cand_source: dict, job_source: dict, *, partial: bool = False) -> dict:
    resume_src = cand_source["sources"][0]
    if partial:
        configs = {
            "B": configuration_result(0.5),
            "BU": configuration_result(None, status="unavailable"),
            "BT": configuration_result(None, status="unavailable"),
            "BTU": configuration_result(None, status="unavailable"),
        }
        stages = {
            "B": {"status": "ready", "reason": None},
            "U": {"status": "unavailable", "reason": "llm_unavailable"},
            "T_base": {"status": "unavailable", "reason": "llm_unavailable"},
            "T_both": {"status": "unavailable", "reason": "llm_unavailable"},
        }
        evidence = [
            {
                "evidence_id": "e1",
                "origin": "B",
                "uri": "esco:python",
                "credit": 1.0,
                "status": "accepted",
                "source": _quote(resume_src, "Python"),
                "relation": "exact",
                "supporting_uri": None,
                "call_id": None,
                "knowledge_citation": None,
            }
        ]
        contributions = [
            {
                "requirement_uri": "esco:python",
                "requirement_weight": 1.0,
                "credits": {"B": 1.0, "BU": None, "BT": None, "BTU": None},
            },
            {
                "requirement_uri": "esco:sql",
                "requirement_weight": 1.0,
                "credits": {"B": 0.0, "BU": None, "BT": None, "BTU": None},
            },
        ]
    else:
        configs = {
            "B": configuration_result(0.5),
            "BU": configuration_result(1.0),
            "BT": configuration_result(0.75),
            "BTU": configuration_result(1.0),
        }
        stages = {k: {"status": "ready", "reason": None} for k in ("B", "U", "T_base", "T_both")}
        evidence = [
            {
                "evidence_id": "e1",
                "origin": "B",
                "uri": "esco:python",
                "credit": 1.0,
                "status": "accepted",
                "source": _quote(resume_src, "Python"),
                "relation": "exact",
                "supporting_uri": None,
                "call_id": None,
                "knowledge_citation": None,
            },
            {
                "evidence_id": "e2",
                "origin": "U",
                "uri": "esco:sql",
                "credit": 1.0,
                "status": "accepted",
                "source": _quote(resume_src, "SQL"),
                "relation": "profile_link",
                "supporting_uri": None,
                "call_id": "call-u-1",
                "knowledge_citation": None,
            },
            {
                "evidence_id": "e3",
                "origin": "T_base",
                "uri": "esco:sql",
                "credit": 0.5,
                "status": "accepted",
                "source": _quote(resume_src, "SQL"),
                "relation": "transfer",
                "supporting_uri": "esco:db",
                "call_id": "call-t-1",
                "knowledge_citation": {"source": "wikipedia", "title": "SQL"},
            },
        ]
        contributions = [
            {
                "requirement_uri": "esco:python",
                "requirement_weight": 1.0,
                "credits": {"B": 1.0, "BU": 1.0, "BT": 1.0, "BTU": 1.0},
            },
            {
                "requirement_uri": "esco:sql",
                "requirement_weight": 1.0,
                "credits": {"B": 0.0, "BU": 1.0, "BT": 0.5, "BTU": 1.0},
            },
        ]

    return {
        "schema_version": SCHEMA_VERSION,
        "execution_mode": "live",
        "method": "weighted_requirement_coverage",
        "threshold": 0.25,
        "omega": 0.5,
        "configurations": configs,
        "stages": stages,
        "requirements": [
            {
                "uri": "esco:python",
                "label": "Python",
                "weight": 1.0,
                "source_mentions": [_quote(job_source, "Python")],
            },
            {
                "uri": "esco:sql",
                "label": "SQL",
                "weight": 1.0,
                "source_mentions": [_quote(job_source, "SQL")],
            },
        ],
        "evidence": evidence,
        "contributions": contributions,
        "provenance": {"worker_version": "test-fixture"},
        "limitations": ["Synthetic fixture for API structural tests."],
    }


def _seed_screening_run(
    db,
    *,
    cand_id: ObjectId,
    job_id: ObjectId,
    cand_rev: str,
    job_rev: str,
    status: str = "done",
    result: dict | None = None,
    progress: dict | None = None,
    error: dict | None = None,
    execution_mode: str = "live",
) -> dict:
    now = utcnow()
    doc = {
        "_id": ObjectId(),
        "schema_version": SCHEMA_VERSION,
        "candidate_user_id": cand_id,
        "job_id": job_id,
        "requested_by": cand_id,
        "execution_mode": execution_mode,
        "candidate_revision": cand_rev,
        "job_revision": job_rev,
        "status": status,
        "created_at": now - timedelta(seconds=10),
        "started_at": now - timedelta(seconds=5) if status != "requested" else None,
        "finished_at": now if status in ("done", "partial", "failed") else None,
        "updated_at": now,
        "progress": progress,
        "result": result,
        "error": error,
        "lease_until": None,
        "claim_token": None,
    }
    db.screening_runs.insert_one(doc)
    return doc


# --- Auth & role enforcement ---


def test_screening_endpoints_require_authentication(api):
    fake_id = str(ObjectId())
    post_resp = api.post("/api/v1/me/screening-runs", {"job_id": fake_id}, format="json")
    assert post_resp.status_code == 401
    assert api.get(f"/api/v1/me/screening-runs/{fake_id}").status_code == 401
    assert api.get("/api/v1/me/screening-capabilities").status_code == 401


def test_screening_endpoints_reject_employer_and_admin_with_403(api):
    fake_id = str(ObjectId())
    for role in ("employer", "admin"):
        as_user(api, f"{role}@acme.com", role)
        for resp in (
            api.post("/api/v1/me/screening-runs", {"job_id": fake_id}, format="json"),
            api.get(f"/api/v1/me/screening-runs/{fake_id}"),
            api.get("/api/v1/me/screening-capabilities"),
        ):
            assert resp.status_code == 403
            assert resp.json()["error"]["code"] == "forbidden"


def test_screening_endpoints_require_role_when_unset(api):
    fake_id = str(ObjectId())
    with clerk_env():
        api.credentials(HTTP_AUTHORIZATION=f"Bearer {make_token(sub='norole', email='n@ex.com')}")
        assert api.get("/api/v1/me").status_code == 200
        for resp in (
            api.post("/api/v1/me/screening-runs", {"job_id": fake_id}, format="json"),
            api.get(f"/api/v1/me/screening-runs/{fake_id}"),
            api.get("/api/v1/me/screening-capabilities"),
        ):
            assert resp.status_code == 403
            assert resp.json()["error"]["code"] == "role_required"


# --- POST /api/v1/me/screening-runs ---


def test_create_screening_run_validation_and_missing_inputs(api, db):
    cand_id = _ensure_user(api, CANDIDATE_A, "candidate")
    open_job = _seed_job(db)
    draft_job = _seed_job(db, status="draft")
    closed_job = _seed_job(db, status="closed")

    # Reject unknown fields / submitted actor IDs / arbitrary endpoint URLs.
    for payload in (
        {"job_id": str(open_job["_id"]), "candidate_id": str(cand_id)},
        {"job_id": str(open_job["_id"]), "candidate_user_id": str(cand_id)},
        {"job_id": str(open_job["_id"]), "llm_url": "http://127.0.0.1:8000"},
        {"job_id": str(open_job["_id"]), "execution_mode": "frozen"},
        {},
        {"job_id": ""},
        {"job_id": 123},
    ):
        resp = api.post("/api/v1/me/screening-runs", payload, format="json")
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "validation_error"

    # Malformed or non-open job -> 404.
    for jid in ("bad-id", str(draft_job["_id"]), str(closed_job["_id"]), str(ObjectId())):
        resp = api.post("/api/v1/me/screening-runs", {"job_id": jid}, format="json")
        assert resp.status_code == 404

    # Missing profile -> 409 screening_input_unavailable, no orphan row.
    no_prof = api.post("/api/v1/me/screening-runs", {"job_id": str(open_job["_id"])}, format="json")
    assert no_prof.status_code == 409
    assert no_prof.json()["error"]["code"] == "screening_input_unavailable"
    assert no_prof.json()["error"]["details"]["reason"] == "profile_missing"

    # Unready primary resume -> 409 screening_input_unavailable.
    _seed_profile_and_resume(db, cand_id, resume_status="failed")
    unready = api.post("/api/v1/me/screening-runs", {"job_id": str(open_job["_id"])}, format="json")
    assert unready.status_code == 409
    assert unready.json()["error"]["code"] == "screening_input_unavailable"
    assert unready.json()["error"]["details"]["reason"] == "primary_resume_not_ready"
    assert db.screening_runs.count_documents({}) == 0


def test_create_screening_run_lifecycle_and_atomic_duplicate_protection(api, db, monkeypatch):
    cand_a = _ensure_user(api, CANDIDATE_A, "candidate")
    cand_b = _ensure_user(api, CANDIDATE_B, "candidate")
    _seed_profile_and_resume(db, cand_a)
    _seed_profile_and_resume(db, cand_b)
    job1 = _seed_job(db, title="Role 1")
    job2 = _seed_job(db, title="Role 2")

    as_user(api, CANDIDATE_A, "candidate")
    resp = api.post("/api/v1/me/screening-runs", {"job_id": str(job1["_id"])}, format="json")
    assert resp.status_code == 202
    body = resp.json()
    assert body == {
        "run_id": body["run_id"],
        "status": "requested",
        "candidate_id": str(cand_a),
        "job_id": str(job1["_id"]),
        "execution_mode": "live",
    }

    stored = db.screening_runs.find_one({"_id": ObjectId(body["run_id"])})
    assert stored is not None
    assert stored["schema_version"] == SCHEMA_VERSION
    assert stored["status"] == "requested"
    assert stored["requested_by"] == cand_a
    assert stored["execution_mode"] == "live"
    assert stored["lease_until"] is None
    assert stored["claim_token"] is None
    assert db.events.count_documents({"type": "screening_run.requested"}) == 1

    # Normal duplicate requested -> 409 screening_run_in_progress with details.run_id.
    dup = api.post("/api/v1/me/screening-runs", {"job_id": str(job1["_id"])}, format="json")
    assert dup.status_code == 409
    assert dup.json()["error"]["code"] == "screening_run_in_progress"
    assert dup.json()["error"]["details"]["run_id"] == body["run_id"]

    # Atomic DuplicateKeyError path when racing past pre-check while status=running.
    db.screening_runs.update_one({"_id": stored["_id"]}, {"$set": {"status": "running"}})
    import api.repositories.screening as screening_repo

    real_find_active = screening_repo.find_active_run
    calls = {"n": 0}

    def _race_then_real(candidate_user_id, job_id):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return real_find_active(candidate_user_id, job_id)

    monkeypatch.setattr(screening_repo, "find_active_run", _race_then_real)
    dup_race = api.post("/api/v1/me/screening-runs", {"job_id": str(job1["_id"])}, format="json")
    assert dup_race.status_code == 409
    assert dup_race.json()["error"]["code"] == "screening_run_in_progress"
    assert dup_race.json()["error"]["details"]["run_id"] == body["run_id"]
    monkeypatch.undo()

    # Same candidate can still queue a different job; candidate B can queue job1.
    resp_j2 = api.post("/api/v1/me/screening-runs", {"job_id": str(job2["_id"])}, format="json")
    assert resp_j2.status_code == 202
    as_user(api, CANDIDATE_B, "candidate")
    resp_b = api.post("/api/v1/me/screening-runs", {"job_id": str(job1["_id"])}, format="json")
    assert resp_b.status_code == 202

    # Once candidate A's run finishes, candidate A can request again for job1.
    as_user(api, CANDIDATE_A, "candidate")
    db.screening_runs.update_one({"_id": stored["_id"]}, {"$set": {"status": "failed"}})
    resp_retry = api.post("/api/v1/me/screening-runs", {"job_id": str(job1["_id"])}, format="json")
    assert resp_retry.status_code == 202
    assert resp_retry.json()["run_id"] != body["run_id"]


# --- GET /api/v1/me/screening-runs/{run_id} ---


def test_latest_screening_restores_only_the_callers_run_for_the_selected_job(api, db):
    cand = _ensure_user(api, CANDIDATE_A, "candidate")
    profile, resume = _seed_profile_and_resume(db, cand)
    job = _seed_job(db)
    source = build_candidate_source(profile, resume)
    vacancy = build_job_source(job)
    run = _seed_screening_run(
        db,
        cand_id=cand,
        job_id=job["_id"],
        cand_rev=source["revision"],
        job_rev=vacancy["revision"],
        result=_build_live_result(source, vacancy, partial=False),
    )
    url = f"/api/v1/me/screening-runs?job_id={job['_id']}"
    restored = api.get(url)
    assert restored.status_code == 200
    assert restored.json()["run_id"] == str(run["_id"])
    assert restored.json()["result"]["configurations"]["BTU"]["score"] == 1.0
    assert api.get(f"/api/v1/me/screening-runs?job_id={ObjectId()}").status_code == 204
    as_user(api, CANDIDATE_B, "candidate")
    assert api.get(url).status_code == 204
    as_user(api, CANDIDATE_A, "candidate")
    db.resumes.update_one({"_id": resume["_id"]}, {"$set": {"text": "An edited resume."}})
    assert api.get(url).json()["status"] == "stale"
    assert api.get(url).json()["result"] is None


def test_public_quotes_strip_unknown_fields_and_embedded_private_metadata(api, db):
    cand = _ensure_user(api, CANDIDATE_A, "candidate")
    profile, resume = _seed_profile_and_resume(db, cand)
    job = _seed_job(db)
    candidate_source = build_candidate_source(profile, resume)
    job_source = build_job_source(job)
    result = _build_live_result(candidate_source, job_source, partial=False)
    result["evidence"][0]["source"]["raw_cv"] = "PRIVATE_SNAPSHOT_SENTINEL"
    result["requirements"][0]["source_mentions"][0]["api_key"] = "PRIVATE_KEY_SENTINEL"
    result["provenance"]["detail"] = "Could not open /Users/private/private.db: missing"
    run = _seed_screening_run(
        db,
        cand_id=cand,
        job_id=job["_id"],
        cand_rev=candidate_source["revision"],
        job_rev=job_source["revision"],
        result=result,
    )
    response = api.get(f"/api/v1/me/screening-runs/{run['_id']}")
    assert response.status_code == 200
    assert "PRIVATE_SNAPSHOT_SENTINEL" not in response.text
    assert "PRIVATE_KEY_SENTINEL" not in response.text
    assert "/Users/private" not in response.text
    quote_keys = {"source_kind", "source_id", "text_sha256", "quote", "start", "end"}
    assert set(response.json()["result"]["evidence"][0]["source"]) == quote_keys


def test_get_screening_run_ownership_lifecycle_and_sanitization(api, db):
    cand_a = _ensure_user(api, CANDIDATE_A, "candidate")
    _ensure_user(api, CANDIDATE_B, "candidate")
    profile_a, resume_a = _seed_profile_and_resume(db, cand_a)
    job = _seed_job(db)
    cand_source = build_candidate_source(profile_a, resume_a)
    job_source = build_job_source(job)

    live_result = _build_live_result(cand_source, job_source, partial=False)
    live_result["provenance"] = {
        "model": "qwen-local",
        "prompt": "SECRET PROMPT DO NOT EXPOSE",
        "api_key": "sk-secret-value",
        "asset_path": "/Users/private/weights.bin",
        "raw_text": "SECRET RAW TEXT",
    }
    run_done = _seed_screening_run(
        db,
        cand_id=cand_a,
        job_id=job["_id"],
        cand_rev=cand_source["revision"],
        job_rev=job_source["revision"],
        status="done",
        result=live_result,
        progress={"stage": "done", "prompt": "LEAKED_PROMPT", "local_path": "/Users/x/y"},
    )

    as_user(api, CANDIDATE_A, "candidate")
    resp = api.get(f"/api/v1/me/screening-runs/{run_done['_id']}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["run_id"] == str(run_done["_id"])
    assert body["status"] == "done"
    assert body["candidate_id"] == str(cand_a)
    assert body["job_id"] == str(job["_id"])
    assert body["execution_mode"] == "live"
    assert body["result"]["configurations"]["BTU"]["score"] == 1.0
    assert body["result"]["evidence"][2]["origin"] == "T_base"
    assert body["result"]["evidence"][2]["credit"] == 0.5
    assert "SECRET PROMPT" not in resp.text
    assert "sk-secret-value" not in resp.text
    assert "/Users/private" not in resp.text
    assert "LEAKED_PROMPT" not in resp.text
    assert "/Users/x/y" not in resp.text

    # Other user and malformed IDs -> 404.
    as_user(api, CANDIDATE_B, "candidate")
    assert api.get(f"/api/v1/me/screening-runs/{run_done['_id']}").status_code == 404
    as_user(api, CANDIDATE_A, "candidate")
    assert api.get("/api/v1/me/screening-runs/not-valid").status_code == 404
    assert api.get(f"/api/v1/me/screening-runs/{ObjectId()}").status_code == 404

    # Failed run returns sanitized error only and result=null.
    run_failed = _seed_screening_run(
        db,
        cand_id=cand_a,
        job_id=job["_id"],
        cand_rev=cand_source["revision"],
        job_rev=job_source["revision"],
        status="failed",
        error={"code": "worker_lease_expired", "message": "Worker lease expired."},
    )
    failed_resp = api.get(f"/api/v1/me/screening-runs/{run_failed['_id']}")
    assert failed_resp.status_code == 200
    assert failed_resp.json()["status"] == "failed"
    assert failed_resp.json()["result"] is None
    assert failed_resp.json()["error"] == {
        "code": "worker_lease_expired",
        "message": "Worker lease expired.",
    }


def test_get_screening_run_partial_and_unscorable_null_not_zero(api, db):
    cand_a = _ensure_user(api, CANDIDATE_A, "candidate")
    profile_a, resume_a = _seed_profile_and_resume(db, cand_a)
    job = _seed_job(db)
    cand_source = build_candidate_source(profile_a, resume_a)
    job_source = build_job_source(job)

    partial_result = _build_live_result(cand_source, job_source, partial=True)
    # Even if DB mistakenly wrote status="done", never advertise partial result as full done.
    run_partial = _seed_screening_run(
        db,
        cand_id=cand_a,
        job_id=job["_id"],
        cand_rev=cand_source["revision"],
        job_rev=job_source["revision"],
        status="done",
        result=partial_result,
    )
    as_user(api, CANDIDATE_A, "candidate")
    resp = api.get(f"/api/v1/me/screening-runs/{run_partial['_id']}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "partial"
    assert body["result"]["configurations"]["B"] == {
        "status": "ready",
        "score": 0.5,
        "advances": True,
    }
    assert body["result"]["configurations"]["BU"] == {
        "status": "unavailable",
        "score": None,
        "advances": None,
    }
    assert body["result"]["configurations"]["BTU"]["score"] is None

    # Job with zero extracted requirements -> all four configs unscorable with null score.
    unscorable_result = {
        "schema_version": SCHEMA_VERSION,
        "execution_mode": "live",
        "method": "weighted_requirement_coverage",
        "threshold": 0.25,
        "omega": 0.5,
        "configurations": {
            k: configuration_result(None, status="unscorable") for k in ("B", "BU", "BT", "BTU")
        },
        "stages": {
            "B": {"status": "ready", "reason": None},
            "U": {"status": "not_needed", "reason": "no_requirements"},
            "T_base": {"status": "not_needed", "reason": "no_requirements"},
            "T_both": {"status": "not_needed", "reason": "no_requirements"},
        },
        "requirements": [],
        "evidence": [],
        "contributions": [],
        "provenance": {},
        "limitations": [],
    }
    run_unscorable = _seed_screening_run(
        db,
        cand_id=cand_a,
        job_id=job["_id"],
        cand_rev=cand_source["revision"],
        job_rev=job_source["revision"],
        status="done",
        result=unscorable_result,
    )
    resp_unscorable = api.get(f"/api/v1/me/screening-runs/{run_unscorable['_id']}")
    assert resp_unscorable.status_code == 200
    assert resp_unscorable.json()["status"] == "done"
    for cfg in ("B", "BU", "BT", "BTU"):
        assert resp_unscorable.json()["result"]["configurations"][cfg] == {
            "status": "unscorable",
            "score": None,
            "advances": None,
        }


def test_get_screening_run_stale_sources_and_tampered_quotes(api, db):
    cand_a = _ensure_user(api, CANDIDATE_A, "candidate")
    profile_a, resume_a = _seed_profile_and_resume(db, cand_a)
    job = _seed_job(db)
    cand_source = build_candidate_source(profile_a, resume_a)
    job_source = build_job_source(job)
    live_result = _build_live_result(cand_source, job_source, partial=False)

    run_done = _seed_screening_run(
        db,
        cand_id=cand_a,
        job_id=job["_id"],
        cand_rev=cand_source["revision"],
        job_rev=job_source["revision"],
        status="done",
        result=live_result,
    )

    as_user(api, CANDIDATE_A, "candidate")

    # 1. Tampered quote on fresh sources -> 409 screening_evidence_invalid, no quote leaked.
    bad_result = copy.deepcopy(live_result)
    bad_result["evidence"][0]["source"]["quote"] = "POISONED_FAKE_QUOTE"
    db.screening_runs.update_one({"_id": run_done["_id"]}, {"$set": {"result": bad_result}})
    tampered = api.get(f"/api/v1/me/screening-runs/{run_done['_id']}")
    assert tampered.status_code == 409
    assert tampered.json()["error"]["code"] == "screening_evidence_invalid"
    assert "POISONED_FAKE_QUOTE" not in tampered.text

    # Frozen mode stored in a live run -> 409 screening_evidence_invalid.
    frozen_result = copy.deepcopy(live_result)
    frozen_result["execution_mode"] = "frozen"
    db.screening_runs.update_one({"_id": run_done["_id"]}, {"$set": {"result": frozen_result}})
    assert api.get(f"/api/v1/me/screening-runs/{run_done['_id']}").status_code == 409

    # Restore valid result, then mutate sources -> stale with result=null and no old quotes leaked.
    db.screening_runs.update_one({"_id": run_done["_id"]}, {"$set": {"result": live_result}})

    # Edit profile -> stale.
    db.profiles.update_one(
        {"_id": profile_a["_id"]},
        {"$set": {"career.skills": ["Python", "SQL", "Rust"]}},
    )
    stale_prof = api.get(f"/api/v1/me/screening-runs/{run_done['_id']}")
    assert stale_prof.status_code == 200
    assert stale_prof.json()["status"] == "stale"
    assert stale_prof.json()["result"] is None
    assert "Built Python" not in stale_prof.text
    assert db.screening_runs.find_one({"_id": run_done["_id"]})["status"] == "done"

    # Restore profile, edit resume text -> stale.
    db.profiles.update_one(
        {"_id": profile_a["_id"]},
        {"$set": {"career.skills": ["Python", "SQL"]}},
    )
    db.resumes.update_one({"_id": resume_a["_id"]}, {"$set": {"text": "Edited resume text."}})
    stale_res = api.get(f"/api/v1/me/screening-runs/{run_done['_id']}")
    assert stale_res.status_code == 200
    assert stale_res.json()["status"] == "stale"
    assert stale_res.json()["result"] is None

    # Restore resume, close job -> stale.
    db.resumes.update_one({"_id": resume_a["_id"]}, {"$set": {"text": resume_a["text"]}})
    db.jobs.update_one({"_id": job["_id"]}, {"$set": {"status": "closed"}})
    stale_closed = api.get(f"/api/v1/me/screening-runs/{run_done['_id']}")
    assert stale_closed.status_code == 200
    assert stale_closed.json()["status"] == "stale"
    assert stale_closed.json()["result"] is None


# --- GET /api/v1/me/screening-capabilities ---


def test_screening_capabilities_heartbeat_freshness_and_partial_states(api, db):
    _ensure_user(api, CANDIDATE_A, "candidate")

    # Missing heartbeat -> unavailable.
    missing = api.get("/api/v1/me/screening-capabilities")
    assert missing.status_code == 200
    assert missing.json() == {
        "schema_version": SCHEMA_VERSION,
        "worker_status": "unavailable",
        "updated_at": None,
        "stages": {
            "B": {"status": "unavailable", "reason": "worker_heartbeat_missing"},
            "U": {"status": "unavailable", "reason": "worker_heartbeat_missing"},
            "T": {"status": "unavailable", "reason": "worker_heartbeat_missing"},
        },
    }

    # Heartbeat older than 120s -> unavailable.
    db.screening_runtime.replace_one(
        {"_id": "default"},
        {
            "_id": "default",
            "updated_at": utcnow() - timedelta(seconds=125),
            "worker_status": "ready",
            "stages": {
                "B": {"status": "ready", "reason": None},
                "U": {"status": "ready", "reason": None},
                "T": {"status": "ready", "reason": None},
            },
        },
        upsert=True,
    )
    stale = api.get("/api/v1/me/screening-capabilities")
    assert stale.status_code == 200
    assert stale.json()["worker_status"] == "unavailable"
    assert stale.json()["updated_at"] is not None
    assert stale.json()["stages"]["B"]["status"] == "unavailable"
    assert stale.json()["stages"]["B"]["reason"] == "worker_heartbeat_stale"

    # Fresh partial heartbeat (never advertises ready if any stage is unavailable).
    db.screening_runtime.replace_one(
        {"_id": "default"},
        {
            "_id": "default",
            "updated_at": utcnow() - timedelta(seconds=10),
            "worker_status": "ready",  # worker misreported; API enforces truthful downgrade
            "stages": {
                "B": {"status": "ready", "reason": None},
                "U": {"status": "unavailable", "reason": "llm_unconfigured"},
                "T": {"status": "unavailable", "reason": "wikipedia_index_missing"},
            },
        },
        upsert=True,
    )
    partial = api.get("/api/v1/me/screening-capabilities")
    assert partial.status_code == 200
    assert partial.json()["worker_status"] == "partial"
    assert partial.json()["stages"] == {
        "B": {"status": "ready", "reason": None},
        "U": {"status": "unavailable", "reason": "llm_unconfigured"},
        "T": {"status": "unavailable", "reason": "wikipedia_index_missing"},
    }

    # Fresh ready heartbeat.
    db.screening_runtime.replace_one(
        {"_id": "default"},
        {
            "_id": "default",
            "updated_at": utcnow(),
            "worker_status": "ready",
            "stages": {
                "B": {"status": "ready", "reason": None},
                "U": {"status": "ready", "reason": None},
                "T": {"status": "ready", "reason": None},
            },
        },
        upsert=True,
    )
    ready = api.get("/api/v1/me/screening-capabilities")
    assert ready.status_code == 200
    assert ready.json()["worker_status"] == "ready"


def test_screening_openapi_schema_validates_without_warnings(tmp_path):
    out = tmp_path / "screening-schema.yml"
    call_command("spectacular", "--validate", "--fail-on-warn", "--file", str(out))
    content = out.read_text(encoding="utf-8")
    assert "/api/v1/me/screening-runs:" in content
    assert "/api/v1/me/screening-runs/{run_id}:" in content
    assert "/api/v1/me/screening-capabilities:" in content


def test_no_model_or_worker_imports_or_personal_paths_in_screening_http():
    import api.repositories.screening as screening_repo
    import api.serializers.screening_runs as screening_ser
    import api.views.screening_runs as screening_views

    forbidden = (
        "torch",
        "torch_geometric",
        "sentence_transformers",
        "openai",
        "sqlite3",
        "services.screening_worker",
        "services.matching_worker",
        "/Users/",
    )
    for mod in (screening_repo, screening_ser, screening_views):
        with open(mod.__file__, encoding="utf-8") as fh:
            src = fh.read()
        for token in forbidden:
            assert token not in src, f"Forbidden token {token!r} in {mod.__name__}"
