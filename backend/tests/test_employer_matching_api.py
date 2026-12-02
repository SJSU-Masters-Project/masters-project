"""Tests for employer job-scoped matching and strict public-evidence privacy policy."""

from api.matching_contract import (
    DEFAULT_MODEL,
    SCHEMA_VERSION,
    build_job_source,
    build_public_candidate_source,
    public_candidate_pool_revision,
)
from api.timeutils import utcnow
from bson import ObjectId
from tests.conftest import as_user

EMPLOYER_A = "emp-a@example.test"
EMPLOYER_B = "emp-b@example.test"
CAND_PUB_1 = "cand-pub-1@example.test"
CAND_PUB_2 = "cand-pub-2@example.test"
CAND_PRIV = "cand-priv@example.test"


def _create_open_job(api, employer_email: str, *, title="Python Engineer", skills=None):
    as_user(api, employer_email, "employer")
    comp = api.post("/api/v1/companies", {"name": f"Co {employer_email}"}, format="json")
    assert comp.status_code == 201
    job = api.post(
        "/api/v1/jobs",
        {
            "title": title,
            "description": (
                "Build scalable Python and SQL backend services, APIs, and distributed "
                "data pipelines with strong automated testing."
            ),
            "location": "San Jose, CA",
            "work_mode": "remote",
            "employment_type": "full_time",
            "openings": 1,
            "skills": skills or [{"name": "Python", "required": True}],
        },
        format="json",
    )
    assert job.status_code == 201
    jid = job.json()["id"]
    pub = api.post(f"/api/v1/jobs/{jid}/publish")
    assert pub.status_code == 200
    return jid


def _create_candidate(api, db, email: str, *, visibility: str, headline: str, skills: list[str]):
    as_user(api, email, "candidate")
    uid = api.get("/api/v1/me").json()["id"]
    resp = api.put(
        "/api/v1/profiles/me",
        {
            "visibility": visibility,
            "personal": {"fullName": f"User {email}"},
            "academic": [],
            "certifications": [],
            "achievements": [],
            "career": {"headline": headline, "skills": skills},
            "jobPreferences": {"targetRoles": [], "employmentTypes": [], "workModes": []},
        },
        format="json",
    )
    assert resp.status_code in (200, 201)
    # Seed a private resume to verify employer matching NEVER reads or quotes resumes
    rid = ObjectId()
    db.resumes.insert_one(
        {
            "_id": rid,
            "user_id": ObjectId(uid),
            "filename": "secret.pdf",
            "content_type": "application/pdf",
            "size_bytes": 100,
            "sha256": "0" * 64,
            "storage": {"backend": "local", "key": "secret"},
            "text": "SECRET RESUME ONLY: Rust and Kubernetes",
            "text_status": "done",
            "text_chars": 39,
            "created_at": utcnow(),
            "deleted_at": None,
        }
    )
    db.profiles.update_one({"user_id": ObjectId(uid)}, {"$set": {"career.resumeId": str(rid)}})
    return uid


def test_employer_job_matching_lifecycle_privacy_and_isolation(api, db):
    job_id = _create_open_job(
        api,
        EMPLOYER_A,
        skills=[
            {"name": "Python", "required": True},
            {"name": "Rust", "required": True},
        ],
    )
    uid_pub1 = _create_candidate(
        api, db, CAND_PUB_1, visibility="public", headline="Python developer", skills=["Python"]
    )
    uid_pub2 = _create_candidate(
        api, db, CAND_PUB_2, visibility="public", headline="Frontend engineer", skills=["React"]
    )
    uid_priv = _create_candidate(
        api, db, CAND_PRIV, visibility="private", headline="Private Python pro", skills=["Python"]
    )

    # Candidate role is rejected with 403
    as_user(api, CAND_PUB_1, "candidate")
    assert api.post(f"/api/v1/jobs/{job_id}/matching-runs", {}, format="json").status_code == 403

    # Other employer (different company) gets 404
    _create_open_job(api, EMPLOYER_B, title="Other Co Job")
    as_user(api, EMPLOYER_B, "employer")
    assert api.post(f"/api/v1/jobs/{job_id}/matching-runs", {}, format="json").status_code == 404
    assert api.get(f"/api/v1/jobs/{job_id}/matches").status_code == 404

    # Owning employer requests run -> 202; duplicate -> 409
    as_user(api, EMPLOYER_A, "employer")
    req = api.post(f"/api/v1/jobs/{job_id}/matching-runs", {}, format="json")
    assert req.status_code == 202
    run_id = req.json()["run_id"]
    dup = api.post(f"/api/v1/jobs/{job_id}/matching-runs", {}, format="json")
    assert dup.status_code == 409
    assert dup.json()["error"]["code"] == "matching_run_in_progress"
    assert dup.json()["error"]["details"]["run_id"] == run_id

    # Seed completed job-scoped results directly (keeps backend tests decoupled from worker)
    job_doc = db.jobs.find_one({"_id": ObjectId(job_id)})
    job_src = build_job_source(job_doc)
    p1 = db.profiles.find_one({"user_id": ObjectId(uid_pub1)})
    p2 = db.profiles.find_one({"user_id": ObjectId(uid_pub2)})
    s1 = build_public_candidate_source(p1)
    s2 = build_public_candidate_source(p2)
    pool_rev = public_candidate_pool_revision([p1, p2])
    now = utcnow()
    p1_src = s1["sources"][0]
    py_start = p1_src["text"].index("Python")
    db.match_scores.insert_many(
        [
            {
                "schema_version": SCHEMA_VERSION,
                "scope": "job",
                "run_id": ObjectId(run_id),
                "candidate_user_id": ObjectId(uid_pub1),
                "job_id": ObjectId(job_id),
                "model": DEFAULT_MODEL,
                "candidate_revision": s1["revision"],
                "job_revision": job_src["revision"],
                "score": 0.85,
                "rank_for_job": 1,
                "evidence_status": "ready",
                "created_at": now,
            },
            {
                "schema_version": SCHEMA_VERSION,
                "scope": "job",
                "run_id": ObjectId(run_id),
                "candidate_user_id": ObjectId(uid_pub2),
                "job_id": ObjectId(job_id),
                "model": DEFAULT_MODEL,
                "candidate_revision": s2["revision"],
                "job_revision": job_src["revision"],
                "score": 0.30,
                "rank_for_job": 2,
                "evidence_status": "no_direct_evidence",
                "created_at": now,
            },
        ]
    )
    db.explanations.insert_one(
        {
            "schema_version": SCHEMA_VERSION,
            "scope": "job",
            "run_id": ObjectId(run_id),
            "candidate_user_id": ObjectId(uid_pub1),
            "job_id": ObjectId(job_id),
            "model": DEFAULT_MODEL,
            "candidate_revision": s1["revision"],
            "job_revision": job_src["revision"],
            "created_at": now,
            "explanation_status": "ready",
            "evidence_kind": "document_evidence",
            "attribution_method": "not_computed",
            "matched_skills": ["Python"],
            "not_evidenced_skills": ["Rust"],
            "evidence": [
                {
                    "requirement": "Python",
                    "skill": "Python",
                    "status": "matched",
                    "source_kind": "profile",
                    "source_id": p1_src["source_id"],
                    "text_sha256": p1_src["text_sha256"],
                    "quote": "Python",
                    "start": py_start,
                    "end": py_start + len("Python"),
                }
            ],
            "graph_paths": [],
        }
    )
    db.score_runs.update_one(
        {"_id": ObjectId(run_id)},
        {
            "$set": {
                "status": "done",
                "candidate_pool_revision": pool_rev,
                "result_count": 2,
                "started_at": now,
                "finished_at": now,
            }
        },
    )

    # Ranked matches list returns only the 2 public candidates in rank_for_job order
    matches = api.get(f"/api/v1/jobs/{job_id}/matches")
    assert matches.status_code == 200
    body = matches.json()
    assert body["status"] == "done"
    assert body["total"] == 2
    assert [it["candidate"]["id"] for it in body["items"]] == [uid_pub1, uid_pub2]
    assert [it["rank"] for it in body["items"]] == [1, 2]
    assert uid_priv not in [it["candidate"]["id"] for it in body["items"]]

    # Public explanation for uid_pub1: Python matched in profile; Rust not evidenced (no resume)
    exp = api.get(
        f"/api/v1/jobs/{job_id}/matches/explanation",
        {"candidate_id": uid_pub1, "run_id": run_id},
    )
    assert exp.status_code == 200
    eb = exp.json()
    assert eb["matched_skills"] == ["Python"]
    assert eb["not_evidenced_skills"] == ["Rust"]
    assert all(ev["source_kind"] == "profile" for ev in eb["evidence"])

    # Private candidate explanation returns 404
    priv_exp = api.get(
        f"/api/v1/jobs/{job_id}/matches/explanation",
        {"candidate_id": uid_priv, "run_id": run_id},
    )
    assert priv_exp.status_code == 404

    # Tampering explanation to inject resume source_kind is rejected with 409
    db.explanations.update_one(
        {"run_id": ObjectId(run_id), "candidate_user_id": ObjectId(uid_pub1)},
        {"$set": {"evidence.0.source_kind": "resume"}},
    )
    bad = api.get(
        f"/api/v1/jobs/{job_id}/matches/explanation",
        {"candidate_id": uid_pub1, "run_id": run_id},
    )
    assert bad.status_code == 409
    assert bad.json()["error"]["code"] == "matching_evidence_invalid"

    # Switching a public candidate to private marks the job run stale
    db.profiles.update_one({"user_id": ObjectId(uid_pub1)}, {"$set": {"visibility": "private"}})
    stale_run = api.get(f"/api/v1/jobs/{job_id}/matching-runs/{run_id}")
    assert stale_run.status_code == 200
    assert stale_run.json()["status"] == "stale"
    stale_list = api.get(f"/api/v1/jobs/{job_id}/matches")
    assert stale_list.json()["status"] == "stale"
    assert stale_list.json()["items"] == []

    # Candidate /api/v1/me/matches is unaffected by employer job runs
    as_user(api, CAND_PUB_2, "candidate")
    assert api.get("/api/v1/me/matches").json()["status"] == "not_run"

    # Suppress unused import warning check
    assert build_job_source(db.jobs.find_one({"_id": ObjectId(job_id)}))["revision"]
