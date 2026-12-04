"""Tests for Matching v1 candidate API endpoints, authorization, freshness, and OpenAPI.

Uses structural MongoDB service fixtures (explicitly test fixtures; live model inference
is verified separately by the isolated matching worker and QA tests).
"""

import json
from datetime import timedelta
from pathlib import Path

import pytest
from api.matching_contract import (
    DEFAULT_MODEL,
    DEFAULT_SCORING_CONFIG,
    SCHEMA_VERSION,
    build_candidate_source,
    build_job_source,
    job_pool_revision,
    model_metadata,
)
from api.timeutils import utcnow
from bson import ObjectId
from django.core.management import call_command
from django.test import override_settings
from tests.clerk_fixtures import clerk_env, make_token
from tests.conftest import as_user

CANDIDATE_A = "cand-a@example.com"
CANDIDATE_B = "cand-b@example.com"
EMPLOYER = "emp@acme.com"


@pytest.fixture(autouse=True)
def _matching_urls():
    with override_settings(ROOT_URLCONF="tests.urls_matching_test"):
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

    profile_id = ObjectId()
    profile_doc = {
        "_id": profile_id,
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
    title: str = "Python Engineer",
    description: str = "Build scalable Python APIs and PostgreSQL services for our team.",
    work_mode: str = "remote",
    employment_type: str = "full_time",
    status: str = "open",
    skills: list[dict] | None = None,
    company_name: str = "Acme Corp",
):
    now = utcnow()
    company_id = ObjectId()
    job_id = ObjectId()
    doc = {
        "_id": job_id,
        "company_id": company_id,
        "company_name": company_name,
        "title": title,
        "description": description,
        "location": "San Jose",
        "work_mode": work_mode,
        "employment_type": employment_type,
        "skills": (
            [{"name": "Python", "required": True}, {"name": "Docker", "required": False}]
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


def _seed_completed_run(
    db,
    *,
    candidate_user_id: ObjectId,
    cand_source: dict,
    open_jobs: list[dict],
    scored_jobs: list[tuple[dict, float, int, dict | None]],
    finished_at=None,
    model: str = DEFAULT_MODEL,
):
    """Fixture helper seeding a coherent done score_run, match_scores, and explanations."""
    now = finished_at or utcnow()
    run_id = ObjectId()
    pool_rev = job_pool_revision(open_jobs)
    run_doc = {
        "_id": run_id,
        "schema_version": SCHEMA_VERSION,
        "candidate_user_id": candidate_user_id,
        "requested_by": candidate_user_id,
        "model": model,
        "model_metadata": model_metadata(model),
        "config": dict(DEFAULT_SCORING_CONFIG),
        "status": "done",
        "candidate_revision": cand_source["revision"],
        "job_pool_revision": pool_rev,
        "created_at": now - timedelta(seconds=5),
        "started_at": now - timedelta(seconds=3),
        "finished_at": now,
        "result_count": len(scored_jobs),
        "error": None,
    }
    db.score_runs.insert_one(run_doc)

    for job_doc, score_val, rank, ev_override in scored_jobs:
        job_source = build_job_source(job_doc)
        ev_status = ev_override["explanation_status"] if ev_override else "ready"
        db.match_scores.insert_one(
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "candidate_user_id": candidate_user_id,
                "job_id": job_doc["_id"],
                "model": model,
                "candidate_revision": cand_source["revision"],
                "job_revision": job_source["revision"],
                "score": score_val,
                "rank_for_candidate": rank,
                "evidence_status": ev_status,
                "created_at": now,
            }
        )
        if ev_override is not False:
            ev = ev_override or {
                "explanation_status": "ready",
                "evidence_kind": "document_evidence",
                "attribution_method": "not_computed",
                "matched_skills": ["Python"],
                "not_evidenced_skills": [],
                "evidence": [
                    {
                        "requirement": "Python",
                        "skill": "Python",
                        "status": "matched",
                        "source_kind": cand_source["sources"][0]["kind"],
                        "source_id": cand_source["sources"][0]["source_id"],
                        "text_sha256": cand_source["sources"][0]["text_sha256"],
                        "quote": "Python",
                        "start": cand_source["sources"][0]["text"].index("Python"),
                        "end": cand_source["sources"][0]["text"].index("Python") + len("Python"),
                    }
                ],
                "graph_paths": [],
            }
            db.explanations.insert_one(
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "candidate_user_id": candidate_user_id,
                    "job_id": job_doc["_id"],
                    "model": model,
                    "candidate_revision": cand_source["revision"],
                    "job_revision": job_source["revision"],
                    "created_at": now,
                    **ev,
                }
            )
    return run_doc


# --- Auth & Role enforcement ---


def test_matching_endpoints_require_authentication(api):
    fake_id = str(ObjectId())
    assert api.post("/api/v1/me/matching-runs", {}, format="json").status_code == 401
    assert api.get(f"/api/v1/me/matching-runs/{fake_id}").status_code == 401
    assert api.get("/api/v1/me/matches").status_code == 401
    assert (
        api.get(f"/api/v1/matches/explanation?job_id={fake_id}&candidate_id={fake_id}").status_code
        == 401
    )


def test_matching_endpoints_reject_employer_and_admin_with_403(api):
    fake_id = str(ObjectId())
    for role in ("employer", "admin"):
        as_user(api, f"{role}@acme.com", role)
        for resp in (
            api.post("/api/v1/me/matching-runs", {}, format="json"),
            api.get(f"/api/v1/me/matching-runs/{fake_id}"),
            api.get("/api/v1/me/matches"),
            api.get(f"/api/v1/matches/explanation?job_id={fake_id}&candidate_id={fake_id}"),
        ):
            assert resp.status_code == 403
            assert resp.json()["error"]["code"] == "forbidden"


def test_matching_endpoints_require_role_when_unset(api):
    fake_id = str(ObjectId())
    with clerk_env():
        api.credentials(HTTP_AUTHORIZATION=f"Bearer {make_token(sub='norole', email='n@ex.com')}")
        assert api.get("/api/v1/me").status_code == 200
        for resp in (
            api.post("/api/v1/me/matching-runs", {}, format="json"),
            api.get(f"/api/v1/me/matching-runs/{fake_id}"),
            api.get("/api/v1/me/matches"),
            api.get(f"/api/v1/matches/explanation?job_id={fake_id}&candidate_id={fake_id}"),
        ):
            assert resp.status_code == 403
            assert resp.json()["error"]["code"] == "role_required"


# --- POST /api/v1/me/matching-runs ---


def test_request_run_lifecycle_and_duplicate_inflight_prevention(api, db):
    cand_id = _ensure_user(api, CANDIDATE_A, "candidate")
    _seed_profile_and_resume(db, cand_id)

    resp = api.post("/api/v1/me/matching-runs", {}, format="json")
    assert resp.status_code == 202
    body = resp.json()
    assert body == {
        "run_id": body["run_id"],
        "status": "requested",
        "model": model_metadata(DEFAULT_MODEL),
        "candidate_id": str(cand_id),
    }

    stored = db.score_runs.find_one({"_id": ObjectId(body["run_id"])})
    assert stored is not None
    assert stored["schema_version"] == SCHEMA_VERSION
    assert stored["candidate_user_id"] == cand_id
    assert stored["requested_by"] == cand_id
    assert stored["model"] == DEFAULT_MODEL
    assert stored["status"] == "requested"
    assert stored["job_pool_revision"] is None
    assert stored["result_count"] == 0
    assert db.events.count_documents({"type": "matching_run.requested"}) == 1

    # Duplicate request while requested -> 409 matching_run_in_progress with details.run_id.
    dup = api.post("/api/v1/me/matching-runs", {"model": DEFAULT_MODEL}, format="json")
    assert dup.status_code == 409
    assert dup.json()["error"]["code"] == "matching_run_in_progress"
    assert dup.json()["error"]["details"]["run_id"] == body["run_id"]

    # Duplicate request while running -> also 409.
    db.score_runs.update_one({"_id": stored["_id"]}, {"$set": {"status": "running"}})
    dup2 = api.post("/api/v1/me/matching-runs", {}, format="json")
    assert dup2.status_code == 409
    assert dup2.json()["error"]["code"] == "matching_run_in_progress"
    assert dup2.json()["error"]["details"]["run_id"] == body["run_id"]

    # Another candidate can still request their own run independently.
    cand_b = _ensure_user(api, CANDIDATE_B, "candidate")
    _seed_profile_and_resume(db, cand_b)
    resp_b = api.post("/api/v1/me/matching-runs", {}, format="json")
    assert resp_b.status_code == 202
    assert resp_b.json()["candidate_id"] == str(cand_b)

    # Once candidate A's run completes or fails, candidate A can request again.
    as_user(api, CANDIDATE_A, "candidate")
    db.score_runs.update_one({"_id": stored["_id"]}, {"$set": {"status": "failed"}})
    resp_a2 = api.post("/api/v1/me/matching-runs", {}, format="json")
    assert resp_a2.status_code == 202
    assert resp_a2.json()["run_id"] != body["run_id"]


def test_request_run_rejects_spoofed_candidate_id_and_unknown_model(api, db):
    cand_id = _ensure_user(api, CANDIDATE_A, "candidate")
    _seed_profile_and_resume(db, cand_id)
    other_id = str(ObjectId())

    for payload in (
        {"candidate_id": other_id},
        {"candidate_user_id": other_id, "model": DEFAULT_MODEL},
        {"extra": "field"},
    ):
        resp = api.post("/api/v1/me/matching-runs", payload, format="json")
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "validation_error"

    bad_model = api.post("/api/v1/me/matching-runs", {"model": "gnn_v1"}, format="json")
    assert bad_model.status_code == 400
    assert bad_model.json()["error"]["code"] == "model_unavailable"
    assert db.score_runs.count_documents({}) == 0


def test_request_run_rejects_missing_or_unready_candidate_inputs_without_orphan(api, db):
    cand_id = _ensure_user(api, CANDIDATE_A, "candidate")

    # No profile at all.
    resp1 = api.post("/api/v1/me/matching-runs", {}, format="json")
    assert resp1.status_code == 409
    assert resp1.json()["error"]["code"] == "matching_input_unavailable"
    assert resp1.json()["error"]["details"]["reason"] == "profile_missing"

    # Profile with unready primary resume.
    _seed_profile_and_resume(db, cand_id, resume_status="failed")
    resp2 = api.post("/api/v1/me/matching-runs", {}, format="json")
    assert resp2.status_code == 409
    assert resp2.json()["error"]["code"] == "matching_input_unavailable"
    assert resp2.json()["error"]["details"]["reason"] == "primary_resume_not_ready"

    # Profile with no resume and empty qualification fields.
    db.profiles.delete_many({"user_id": cand_id})
    _seed_profile_and_resume(db, cand_id, link_resume=False, headline="", skills=[])
    resp3 = api.post("/api/v1/me/matching-runs", {}, format="json")
    assert resp3.status_code == 409
    assert resp3.json()["error"]["code"] == "matching_input_unavailable"
    assert resp3.json()["error"]["details"]["reason"] == "candidate_text_empty"
    assert db.score_runs.count_documents({}) == 0


# --- GET /api/v1/me/matching-runs/{run_id} ---


def test_get_run_status_ownership_sanitized_errors_and_stale_classification(api, db):
    cand_a = _ensure_user(api, CANDIDATE_A, "candidate")
    profile_a, resume_a = _seed_profile_and_resume(db, cand_a)
    job = _seed_job(db)
    cand_source = build_candidate_source(profile_a, resume_a)
    run_done = _seed_completed_run(
        db,
        candidate_user_id=cand_a,
        cand_source=cand_source,
        open_jobs=[job],
        scored_jobs=[(job, 0.85, 1, None)],
    )

    resp = api.get(f"/api/v1/me/matching-runs/{run_done['_id']}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["run_id"] == str(run_done["_id"])
    assert body["status"] == "done"
    assert body["model"] == model_metadata(DEFAULT_MODEL)
    assert body["candidate_id"] == str(cand_a)
    assert body["result_count"] == 1
    assert body["error"] is None
    assert body["created_at"] and body["started_at"] and body["finished_at"]

    # Another candidate cannot read this run -> 404.
    _ensure_user(api, CANDIDATE_B, "candidate")
    assert api.get(f"/api/v1/me/matching-runs/{run_done['_id']}").status_code == 404

    # Malformed or missing run id -> 404.
    as_user(api, CANDIDATE_A, "candidate")
    assert api.get("/api/v1/me/matching-runs/not-an-object-id").status_code == 404
    assert api.get(f"/api/v1/me/matching-runs/{ObjectId()}").status_code == 404

    # Failed run returns sanitized error only.
    failed_id = ObjectId()
    db.score_runs.insert_one(
        {
            "_id": failed_id,
            "schema_version": SCHEMA_VERSION,
            "candidate_user_id": cand_a,
            "requested_by": cand_a,
            "model": DEFAULT_MODEL,
            "model_metadata": model_metadata(DEFAULT_MODEL),
            "config": dict(DEFAULT_SCORING_CONFIG),
            "status": "failed",
            "candidate_revision": cand_source["revision"],
            "job_pool_revision": None,
            "created_at": utcnow(),
            "started_at": utcnow(),
            "finished_at": utcnow(),
            "result_count": 0,
            "error": {"code": "inference_failed", "message": "Model inference failed."},
        }
    )
    failed_resp = api.get(f"/api/v1/me/matching-runs/{failed_id}")
    assert failed_resp.status_code == 200
    assert failed_resp.json()["status"] == "failed"
    assert failed_resp.json()["error"] == {
        "code": "inference_failed",
        "message": "Model inference failed.",
    }

    # Editing candidate profile turns done run into stale (without mutating DB status).
    db.profiles.update_one(
        {"_id": profile_a["_id"]},
        {"$set": {"career.skills": ["Python", "SQL", "Rust"]}},
    )
    stale_resp = api.get(f"/api/v1/me/matching-runs/{run_done['_id']}")
    assert stale_resp.status_code == 200
    assert stale_resp.json()["status"] == "stale"
    assert db.score_runs.find_one({"_id": run_done["_id"]})["status"] == "done"


# --- GET /api/v1/me/matches ---


def test_me_matches_default_selection_excludes_failed_and_other_candidates(api, db):
    cand_a = _ensure_user(api, CANDIDATE_A, "candidate")
    cand_b = _ensure_user(api, CANDIDATE_B, "candidate")
    profile_a, resume_a = _seed_profile_and_resume(db, cand_a)
    profile_b, resume_b = _seed_profile_and_resume(db, cand_b)
    job = _seed_job(db)

    # Candidate B has a done run; Candidate A has none yet -> Candidate A gets not_run.
    cand_b_source = build_candidate_source(profile_b, resume_b)
    run_b = _seed_completed_run(
        db,
        candidate_user_id=cand_b,
        cand_source=cand_b_source,
        open_jobs=[job],
        scored_jobs=[(job, 0.9, 1, None)],
    )

    as_user(api, CANDIDATE_A, "candidate")
    empty_resp = api.get("/api/v1/me/matches")
    assert empty_resp.status_code == 200
    assert empty_resp.json() == {
        "run_id": None,
        "status": "not_run",
        "model": None,
        "items": [],
        "total": 0,
        "limit": 20,
        "offset": 0,
    }

    # Explicit other-user run_id -> 404.
    assert api.get(f"/api/v1/me/matches?run_id={run_b['_id']}").status_code == 404

    # Seed an older done run for A, plus a newer failed run for A.
    cand_a_source = build_candidate_source(profile_a, resume_a)
    t_old = utcnow() - timedelta(minutes=5)
    done_a = _seed_completed_run(
        db,
        candidate_user_id=cand_a,
        cand_source=cand_a_source,
        open_jobs=[job],
        scored_jobs=[(job, 0.77, 1, None)],
        finished_at=t_old,
    )
    failed_a_id = ObjectId()
    db.score_runs.insert_one(
        {
            "_id": failed_a_id,
            "schema_version": SCHEMA_VERSION,
            "candidate_user_id": cand_a,
            "requested_by": cand_a,
            "model": DEFAULT_MODEL,
            "model_metadata": model_metadata(DEFAULT_MODEL),
            "config": dict(DEFAULT_SCORING_CONFIG),
            "status": "failed",
            "candidate_revision": cand_a_source["revision"],
            "job_pool_revision": None,
            "created_at": utcnow(),
            "started_at": utcnow(),
            "finished_at": utcnow(),
            "result_count": 0,
            "error": {"code": "inference_failed", "message": "Failed."},
        }
    )

    # Default selects latest completed run for A (done_a), ignoring newer failed_a and B's run.
    resp = api.get("/api/v1/me/matches")
    assert resp.status_code == 200
    body = resp.json()
    assert body["run_id"] == str(done_a["_id"])
    assert body["status"] == "done"
    assert body["total"] == 1
    assert len(body["items"]) == 1
    assert body["items"][0]["rank"] == 1
    assert body["items"][0]["score"] == 0.77
    assert body["items"][0]["job"]["id"] == str(job["_id"])
    assert "confidence_band" not in body["items"][0]

    # Explicit failed run returns empty items and status="failed".
    failed_resp = api.get(f"/api/v1/me/matches?run_id={failed_a_id}")
    assert failed_resp.status_code == 200
    assert failed_resp.json()["status"] == "failed"
    assert failed_resp.json()["items"] == []
    assert failed_resp.json()["total"] == 0


def test_me_matches_filters_before_pagination_and_preserves_server_rank(api, db):
    cand_a = _ensure_user(api, CANDIDATE_A, "candidate")
    profile_a, resume_a = _seed_profile_and_resume(db, cand_a)
    cand_source = build_candidate_source(profile_a, resume_a)

    # Ranks 1..5: only ranks 2, 4, 5 are remote + full_time + match q="Python".
    j1 = _seed_job(db, title="Go Onsite", work_mode="on_site", employment_type="full_time")
    j2 = _seed_job(
        db,
        title="Python Remote 1",
        description="Build Python backend APIs.",
        work_mode="remote",
        employment_type="full_time",
    )
    j3 = _seed_job(
        db,
        title="Python Contract",
        description="Build Python scripts.",
        work_mode="remote",
        employment_type="contract",
    )
    j4 = _seed_job(
        db,
        title="Python Remote 2",
        description="Maintain Python data pipelines.",
        work_mode="remote",
        employment_type="full_time",
    )
    j5 = _seed_job(
        db,
        title="Senior Python Remote 3",
        description="Lead Python architecture.",
        work_mode="remote",
        employment_type="full_time",
    )
    open_jobs = [j1, j2, j3, j4, j5]

    _seed_completed_run(
        db,
        candidate_user_id=cand_a,
        cand_source=cand_source,
        open_jobs=open_jobs,
        scored_jobs=[
            (j1, 0.95, 1, None),
            (j2, 0.88, 2, None),
            (j3, 0.80, 3, None),
            (j4, 0.72, 4, None),
            (j5, 0.61, 5, None),
        ],
    )

    # Filter before pagination: limit=1&offset=1 should skip rank 2 and return rank 4!
    resp = api.get(
        "/api/v1/me/matches?q=python&work_mode=remote&employment_type=full_time&limit=1&offset=1"
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "done"
    assert body["total"] == 3
    assert body["limit"] == 1
    assert body["offset"] == 1
    assert len(body["items"]) == 1
    assert body["items"][0]["job"]["id"] == str(j4["_id"])
    assert body["items"][0]["rank"] == 4
    assert body["items"][0]["score"] == 0.72


def test_me_matches_closed_jobs_and_stale_sources_and_mismatched_revisions(api, db):
    cand_a = _ensure_user(api, CANDIDATE_A, "candidate")
    profile_a, resume_a = _seed_profile_and_resume(db, cand_a)
    cand_source = build_candidate_source(profile_a, resume_a)
    j_open = _seed_job(db, title="Open Role")
    j_to_close = _seed_job(db, title="Closing Role")
    run_doc = _seed_completed_run(
        db,
        candidate_user_id=cand_a,
        cand_source=cand_source,
        open_jobs=[j_open, j_to_close],
        scored_jobs=[(j_to_close, 0.91, 1, None), (j_open, 0.75, 2, None)],
    )

    # Closing a job changes pool revision -> stale and no closed job returned.
    db.jobs.update_one({"_id": j_to_close["_id"]}, {"$set": {"status": "closed"}})
    resp = api.get("/api/v1/me/matches")
    assert resp.status_code == 200
    assert resp.json()["status"] == "stale"
    assert resp.json()["items"] == []
    assert resp.json()["total"] == 0

    # Even if a run's pool_revision matched current open jobs, a closed job row never appears.
    db.score_runs.update_one(
        {"_id": run_doc["_id"]},
        {"$set": {"job_pool_revision": job_pool_revision([j_open])}},
    )
    resp_filtered = api.get("/api/v1/me/matches")
    assert resp_filtered.status_code == 200
    assert resp_filtered.json()["status"] == "done"
    assert [i["job"]["id"] for i in resp_filtered.json()["items"]] == [str(j_open["_id"])]
    assert resp_filtered.json()["items"][0]["rank"] == 2

    # Mismatched record-level job_revision must not be exposed as current.
    db.match_scores.update_one(
        {"run_id": run_doc["_id"], "job_id": j_open["_id"]},
        {"$set": {"job_revision": "tampered-rev"}},
    )
    resp_mismatch = api.get("/api/v1/me/matches")
    assert resp_mismatch.status_code == 200
    assert resp_mismatch.json()["status"] == "stale"
    assert resp_mismatch.json()["items"] == []


# --- GET /api/v1/matches/explanation ---


def test_explanation_happy_path_missing_and_empty_evidence_states(api, db):
    cand_a = _ensure_user(api, CANDIDATE_A, "candidate")
    profile_a, resume_a = _seed_profile_and_resume(db, cand_a)
    cand_source = build_candidate_source(profile_a, resume_a)
    j1 = _seed_job(db, title="Python Role")
    j2 = _seed_job(db, title="No Evidence Role")
    j3 = _seed_job(db, title="Missing Explanation Role")

    run_doc = _seed_completed_run(
        db,
        candidate_user_id=cand_a,
        cand_source=cand_source,
        open_jobs=[j1, j2, j3],
        scored_jobs=[
            (j1, 0.88, 1, None),
            (
                j2,
                0.35,
                2,
                {
                    "explanation_status": "no_direct_evidence",
                    "evidence_kind": "document_evidence",
                    "attribution_method": "not_computed",
                    "matched_skills": [],
                    "not_evidenced_skills": ["Kubernetes"],
                    "evidence": [],
                    "graph_paths": [],
                },
            ),
            (j3, 0.25, 3, False),  # match_score exists without explanation
        ],
    )

    resp1 = api.get(f"/api/v1/matches/explanation?job_id={j1['_id']}&candidate_id={cand_a}")
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["run_id"] == str(run_doc["_id"])
    assert body1["candidate_id"] == str(cand_a)
    assert body1["job_id"] == str(j1["_id"])
    assert body1["model"] == model_metadata(DEFAULT_MODEL)
    assert body1["explanation_status"] == "ready"
    assert body1["evidence_kind"] == "document_evidence"
    assert body1["attribution_method"] == "not_computed"
    assert body1["matched_skills"] == ["Python"]
    assert body1["evidence"][0]["quote"] == "Python"
    assert body1["graph_paths"] == []

    # no_direct_evidence explicitly returns empty evidence.
    resp2 = api.get(f"/api/v1/matches/explanation?job_id={j2['_id']}&candidate_id={cand_a}")
    assert resp2.status_code == 200
    assert resp2.json()["explanation_status"] == "no_direct_evidence"
    assert resp2.json()["evidence"] == []
    assert resp2.json()["not_evidenced_skills"] == ["Kubernetes"]

    # Missing explanation for a done pair -> 404.
    resp3 = api.get(f"/api/v1/matches/explanation?job_id={j3['_id']}&candidate_id={cand_a}")
    assert resp3.status_code == 404

    # Missing required query params -> 400 validation_error.
    assert api.get(f"/api/v1/matches/explanation?job_id={j1['_id']}").status_code == 400


def test_explanation_ownership_pending_failed_stale_mixed_run_and_invalid_evidence(api, db):
    cand_a = _ensure_user(api, CANDIDATE_A, "candidate")
    _ensure_user(api, CANDIDATE_B, "candidate")
    profile_a, resume_a = _seed_profile_and_resume(db, cand_a)
    cand_source = build_candidate_source(profile_a, resume_a)
    j1 = _seed_job(db, title="Python Role")

    run_done = _seed_completed_run(
        db,
        candidate_user_id=cand_a,
        cand_source=cand_source,
        open_jobs=[j1],
        scored_jobs=[(j1, 0.85, 1, None)],
    )

    # Candidate B trying to read Candidate A's explanation -> 404.
    as_user(api, CANDIDATE_B, "candidate")
    assert (
        api.get(
            f"/api/v1/matches/explanation?run_id={run_done['_id']}&job_id={j1['_id']}&candidate_id={cand_a}"
        ).status_code
        == 404
    )

    # Pending run returns schema-shaped pending record without evidence.
    as_user(api, CANDIDATE_A, "candidate")
    run_pending_id = ObjectId()
    db.score_runs.insert_one(
        {
            "_id": run_pending_id,
            "schema_version": SCHEMA_VERSION,
            "candidate_user_id": cand_a,
            "requested_by": cand_a,
            "model": DEFAULT_MODEL,
            "model_metadata": model_metadata(DEFAULT_MODEL),
            "config": dict(DEFAULT_SCORING_CONFIG),
            "status": "running",
            "candidate_revision": cand_source["revision"],
            "job_pool_revision": None,
            "created_at": utcnow(),
            "started_at": utcnow(),
            "finished_at": None,
            "result_count": 0,
            "error": None,
        }
    )
    pending_resp = api.get(
        f"/api/v1/matches/explanation?run_id={run_pending_id}&job_id={j1['_id']}&candidate_id={cand_a}"
    )
    assert pending_resp.status_code == 200
    assert pending_resp.json()["explanation_status"] == "pending"
    assert pending_resp.json()["evidence"] == []

    # Mixed-run prevention: run_pending has no explanation; run_done's explanation is not joined.
    # Also test a second done run lacking an explanation for j1 -> must 404, not fall back.
    run_done2 = _seed_completed_run(
        db,
        candidate_user_id=cand_a,
        cand_source=cand_source,
        open_jobs=[j1],
        scored_jobs=[(j1, 0.82, 1, False)],
        finished_at=utcnow() + timedelta(seconds=10),
    )
    assert (
        api.get(
            f"/api/v1/matches/explanation?run_id={run_done2['_id']}&job_id={j1['_id']}&candidate_id={cand_a}"
        ).status_code
        == 404
    )

    # Failed run -> 409 matching_run_failed.
    run_failed_id = ObjectId()
    db.score_runs.insert_one(
        {
            "_id": run_failed_id,
            "schema_version": SCHEMA_VERSION,
            "candidate_user_id": cand_a,
            "requested_by": cand_a,
            "model": DEFAULT_MODEL,
            "model_metadata": model_metadata(DEFAULT_MODEL),
            "config": dict(DEFAULT_SCORING_CONFIG),
            "status": "failed",
            "candidate_revision": cand_source["revision"],
            "job_pool_revision": None,
            "created_at": utcnow(),
            "started_at": utcnow(),
            "finished_at": utcnow(),
            "result_count": 0,
            "error": {"code": "inference_failed", "message": "Failed."},
        }
    )
    failed_resp = api.get(
        f"/api/v1/matches/explanation?run_id={run_failed_id}&job_id={j1['_id']}&candidate_id={cand_a}"
    )
    assert failed_resp.status_code == 409
    assert failed_resp.json()["error"]["code"] == "matching_run_failed"

    # Tampered evidence -> 409 matching_evidence_invalid with no poisoned quote leaked.
    db.explanations.update_one(
        {"run_id": run_done["_id"], "job_id": j1["_id"]},
        {"$set": {"evidence.0.quote": "POISONED_FAKE_QUOTE"}},
    )
    tampered_resp = api.get(
        f"/api/v1/matches/explanation?run_id={run_done['_id']}&job_id={j1['_id']}&candidate_id={cand_a}"
    )
    assert tampered_resp.status_code == 409
    assert tampered_resp.json()["error"]["code"] == "matching_evidence_invalid"
    assert "POISONED_FAKE_QUOTE" not in tampered_resp.text

    # Stale source -> 409 matching_result_stale.
    db.jobs.update_one(
        {"_id": j1["_id"]},
        {"$set": {"description": "Completely rewritten job text."}},
    )
    stale_resp = api.get(
        f"/api/v1/matches/explanation?run_id={run_done['_id']}&job_id={j1['_id']}&candidate_id={cand_a}"
    )
    assert stale_resp.status_code == 409
    assert stale_resp.json()["error"]["code"] == "matching_result_stale"


def test_empty_job_pool_and_contract_example_key_parity(api, db):
    cand_a = _ensure_user(api, CANDIDATE_A, "candidate")
    profile_a, resume_a = _seed_profile_and_resume(db, cand_a)
    cand_source = build_candidate_source(profile_a, resume_a)

    # Empty eligible job pool completes with status="done" and 0 results.
    empty_run = _seed_completed_run(
        db,
        candidate_user_id=cand_a,
        cand_source=cand_source,
        open_jobs=[],
        scored_jobs=[],
    )
    resp_empty = api.get("/api/v1/me/matches")
    assert resp_empty.status_code == 200
    assert resp_empty.json()["run_id"] == str(empty_run["_id"])
    assert resp_empty.json()["status"] == "done"
    assert resp_empty.json()["items"] == []
    assert resp_empty.json()["total"] == 0

    # Verify response shapes match backend/contracts/matching-v1.examples.json exactly.
    examples_path = (
        Path(__file__).resolve().parent.parent / "contracts" / "matching-v1.examples.json"
    )
    examples = json.loads(examples_path.read_text(encoding="utf-8"))

    req_resp = api.post("/api/v1/me/matching-runs", examples["request"], format="json")
    assert req_resp.status_code == 202
    assert set(req_resp.json().keys()) == set(examples["requested_response"].keys())

    job = _seed_job(db)
    _seed_completed_run(
        db,
        candidate_user_id=cand_a,
        cand_source=cand_source,
        open_jobs=[job],
        scored_jobs=[(job, 0.4, 1, None)],
        finished_at=utcnow() + timedelta(seconds=5),
    )
    matches_resp = api.get("/api/v1/me/matches")
    assert matches_resp.status_code == 200
    assert set(matches_resp.json().keys()) == set(examples["matches_response"].keys())
    assert set(matches_resp.json()["items"][0].keys()) == set(
        examples["matches_response"]["items"][0].keys()
    )

    expl_resp = api.get(f"/api/v1/matches/explanation?job_id={job['_id']}&candidate_id={cand_a}")
    assert expl_resp.status_code == 200
    assert set(expl_resp.json().keys()) == set(examples["explanation_response"].keys())


def test_matching_openapi_schema_validates_without_warnings(tmp_path):
    out = tmp_path / "matching-schema.yml"
    call_command("spectacular", "--validate", "--fail-on-warn", "--file", str(out))
    content = out.read_text(encoding="utf-8")
    assert "/api/v1/me/matching-runs:" in content
    assert "/api/v1/me/matching-runs/{run_id}:" in content
    assert "/api/v1/me/matches:" in content
    assert "/api/v1/matches/explanation:" in content


def test_no_model_or_worker_imports_in_http_modules():
    import api.repositories.matching as matching_repo
    import api.serializers.matching as matching_ser
    import api.views.matching as matching_views

    forbidden = ("torch", "torch_geometric", "sentence_transformers", "services.matching_worker")
    for mod in (matching_repo, matching_ser, matching_views):
        with open(mod.__file__, encoding="utf-8") as fh:
            src = fh.read()
        for name in forbidden:
            assert name not in src, f"Forbidden import {name!r} in {mod.__name__}"


def test_incomplete_done_score_set_is_hidden_in_status_matches_and_explanation(api, db):
    cand = _ensure_user(api, CANDIDATE_A, "candidate")
    profile, resume = _seed_profile_and_resume(db, cand)
    job = _seed_job(db)
    run = _seed_completed_run(
        db,
        candidate_user_id=cand,
        cand_source=build_candidate_source(profile, resume),
        open_jobs=[job],
        scored_jobs=[(job, 0.5, 1, None)],
    )
    db.match_scores.delete_one({"run_id": run["_id"]})
    detail = api.get(f"/api/v1/me/matching-runs/{run['_id']}")
    assert detail.json()["status"] == "stale"
    matches = api.get(f"/api/v1/me/matches?run_id={run['_id']}")
    assert matches.json()["status"] == "stale"
    assert matches.json()["items"] == []
    explanation = api.get(
        f"/api/v1/matches/explanation?run_id={run['_id']}&job_id={job['_id']}&candidate_id={cand}"
    )
    assert explanation.status_code == 409
    assert explanation.json()["error"]["code"] == "matching_result_stale"


def test_experimental_gnn_is_explicitly_opted_in_and_has_pinned_identity(api, db, monkeypatch):
    cand = _ensure_user(api, CANDIDATE_A, "candidate")
    _seed_profile_and_resume(db, cand)
    monkeypatch.setenv("MATCHING_ENABLE_EXPERIMENTAL_GNN", "true")
    response = api.post("/api/v1/me/matching-runs", {"model": "gnn_residual_v1"}, format="json")
    assert response.status_code == 202
    meta = response.json()["model"]
    assert meta["name"] == "gnn_residual_v1"
    assert meta["experimental"] is True
    assert meta["provenance"]["checkpoint_sha256"] == (
        "3c3fc5f89a09b14a5b746207408df9c44c535c1c47cec67bbfd4ed27dd979e91"
    )


def test_modernbert_listwise_is_explicitly_opted_in_with_calibrated_metadata(api, db, monkeypatch):
    cand = _ensure_user(api, CANDIDATE_A, "candidate")
    _seed_profile_and_resume(db, cand)
    disabled = api.post(
        "/api/v1/me/matching-runs", {"model": "modernbert_listwise_v1"}, format="json"
    )
    assert disabled.status_code == 400
    monkeypatch.setenv("MATCHING_ENABLE_MODERNBERT", "true")
    response = api.post(
        "/api/v1/me/matching-runs", {"model": "modernbert_listwise_v1"}, format="json"
    )
    assert response.status_code == 202
    meta = response.json()["model"]
    assert meta["name"] == "modernbert_listwise_v1"
    assert meta["score_type"] == "calibrated_probability"
    assert meta["provenance"]["distillation"] == "listwise_rank_distillm_10k"
    assert meta["provenance"]["calibration"] == "platt_sigmoid"


def test_graph_path_quotes_are_validated_before_returning_an_explanation(api, db):
    cand = _ensure_user(api, CANDIDATE_A, "candidate")
    profile, resume = _seed_profile_and_resume(db, cand)
    job = _seed_job(db)
    run = _seed_completed_run(
        db,
        candidate_user_id=cand,
        cand_source=build_candidate_source(profile, resume),
        open_jobs=[job],
        scored_jobs=[(job, 0.5, 1, None)],
    )
    scope = {"run_id": run["_id"], "job_id": job["_id"]}
    quote = dict(db.explanations.find_one(scope)["evidence"][0])
    quote["quote"] = "POISONED-GRAPH-QUOTE"
    db.explanations.update_one(scope, {"$set": {"graph_paths": [{"source_mentions": [quote]}]}})
    response = api.get(
        f"/api/v1/matches/explanation?run_id={run['_id']}&job_id={job['_id']}&candidate_id={cand}"
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "matching_evidence_invalid"
    assert "POISONED-GRAPH-QUOTE" not in response.content.decode()
