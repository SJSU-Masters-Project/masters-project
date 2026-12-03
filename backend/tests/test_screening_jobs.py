"""Job revisions and requirements, applying, applicant lists, explanations, corrections, deletion,
legal holds and admin endpoints, with screening on; and every screening endpoint 404 with it off."""

from datetime import timedelta

import pytest
from bson import ObjectId
from django.conf import settings
from django.core.management import call_command
from django.core.management.base import CommandError

from api.timeutils import utcnow
from tests.conftest import as_user

URI = "http://data.europa.eu/esco/skill/"
JOB_BODY = {
    "title": "Engineer",
    "description": "We need someone who can do root cause analysis and write reports.",
    "location": "",
    "work_mode": "remote",
    "employment_type": "full_time",
    "skills": [{"name": "Analysis", "required": True}],
    "openings": 1,
}


@pytest.fixture
def screening_on(db):
    settings.SCREENING_ENABLED = True
    db.pipeline_versions.insert_one({"version": "v1-off", "agents": False, "active": True})
    yield
    settings.SCREENING_ENABLED = False


def _employer(api, email="emp@example.com"):
    as_user(api, email, "employer")
    api.get("/api/v1/me")
    api.post("/api/v1/companies", {"name": f"Co {email}"}, format="json")


def _draft(api, email="emp@example.com"):
    _employer(api, email)
    return api.post("/api/v1/jobs", JOB_BODY, format="json").json()["id"]


def _propose(db, job_id, revision=1, status="proposed"):
    db.requirement_proposals.insert_one(
        {
            "job_id": ObjectId(job_id),
            "revision": revision,
            "pipeline_version": "v1-off",
            "status": status,
            "requirements": [
                {"esco_uri": URI + "a", "label": "a", "weight": 1.0, "source": "description"},
                {"esco_uri": URI + "b", "label": "b", "weight": 0.5, "source": "employer"},
            ],
            "needs_match": [
                {
                    "name": "Zorblax",
                    "required": True,
                    "candidates": [{"esco_uri": URI + "z", "label": "z"}],
                }
            ],
            "occupation_uri": None,
        }
    )


def _freeze(api, job_id, rows=None):
    rows = rows or [{"esco_uri": URI + "a", "weight": 1}]
    return api.put(f"/api/v1/jobs/{job_id}/requirements", {"requirements": rows}, format="json")


def _open_job(api, db, email="emp@example.com"):
    job_id = _draft(api, email)
    _propose(db, job_id)
    assert _freeze(api, job_id).status_code == 200
    assert api.post(f"/api/v1/jobs/{job_id}/publish").status_code == 200
    return job_id


def _candidate(api, db, email):
    as_user(api, email, "candidate")
    api.get("/api/v1/me")
    uid = db.users.find_one({"email": email})["_id"]
    rid = db.resumes.insert_one(
        {
            "user_id": uid,
            "filename": "cv.docx",
            "content_type": "application/octet-stream",
            "storage": {"backend": "local", "key": f"resumes/{uid}/x.docx"},
            "deleted_at": None,
            "created_at": utcnow(),
        }
    ).inserted_id
    return uid, rid


def _apply(api, job_id):
    return api.post(f"/api/v1/jobs/{job_id}/applications", {"notice_accepted": True}, format="json")


# Revisions


def test_a_new_job_has_revision_1_and_its_proposal_task(api, db, screening_on):
    job_id = _draft(api)
    job = db.jobs.find_one({"_id": ObjectId(job_id)})
    assert job["revision"] == 1 and job["requirements_version"] == 0
    assert db.tasks.find_one({"kind": "job.process", "key": f"{job_id}:1"})["status"] == "queued"
    assert api.get(f"/api/v1/jobs/{job_id}/requirements").json()["status"] == "pending"


def test_editing_the_description_raises_the_revision_but_the_title_does_not(api, db, screening_on):
    job_id = _draft(api)
    api.patch(f"/api/v1/jobs/{job_id}", {"title": "Senior engineer"}, format="json")
    assert db.jobs.find_one({"_id": ObjectId(job_id)})["revision"] == 1
    assert db.tasks.count_documents({"kind": "job.process"}) == 1
    api.patch(
        f"/api/v1/jobs/{job_id}",
        {"description": "Now we need Python and SQL for data pipelines, and Docker for deploys."},
        format="json",
    )
    assert db.jobs.find_one({"_id": ObjectId(job_id)})["revision"] == 2
    assert db.tasks.find_one({"kind": "job.process", "key": f"{job_id}:2"})["status"] == "queued"


# Requirements and publishing


def test_publish_needs_requirements_saved_for_the_current_revision(api, db, screening_on):
    job_id = _draft(api)
    res = api.post(f"/api/v1/jobs/{job_id}/publish")
    assert res.status_code == 409 and res.json()["error"]["code"] == "requirements_not_reviewed"
    assert _freeze(api, job_id).json()["error"]["code"] == "requirements_not_ready"
    _propose(db, job_id)
    body = _freeze(
        api, job_id, [{"esco_uri": URI + "b", "weight": 1}, {"esco_uri": URI + "z", "weight": 0.5}]
    ).json()
    assert body["status"] == "frozen" and body["frozen"]["version"] == 1
    assert [(r["esco_uri"], r["weight"]) for r in body["frozen"]["requirements"]] == [
        (URI + "b", 1.0),
        (URI + "z", 0.5),
    ]
    assert db.tasks.find_one({"kind": "job.requirements_apply", "key": f"{job_id}:1"})
    assert api.post(f"/api/v1/jobs/{job_id}/publish").status_code == 200


def test_a_freeze_refuses_skills_that_were_not_proposed_or_offered(api, db, screening_on):
    job_id = _draft(api)
    _propose(db, job_id)
    bad = _freeze(api, job_id, [{"esco_uri": URI + "nope", "weight": 1}])
    assert bad.status_code == 400
    assert _freeze(api, job_id, [{"esco_uri": URI + "a", "weight": 0.7}]).status_code == 400


def test_an_edited_open_job_keeps_its_frozen_version_until_saved_again(api, db, screening_on):
    job_id = _open_job(api, db)
    api.patch(
        f"/api/v1/jobs/{job_id}",
        {"description": "Different text that is long enough to pass the validation rule."},
        format="json",
    )
    out = api.get(f"/api/v1/jobs/{job_id}/requirements").json()
    assert out["status"] == "pending" and out["revision"] == 2 and out["frozen"]["version"] == 1
    _propose(db, job_id, revision=2)
    assert _freeze(api, job_id).json()["frozen"]["version"] == 2
    assert db.jobs.find_one({"_id": ObjectId(job_id)})["requirements_version"] == 2


def test_a_failed_proposal_can_be_retried(api, db, screening_on):
    job_id = _draft(api)
    db.tasks.update_one({"key": f"{job_id}:1"}, {"$set": {"status": "dead", "attempts": 5}})
    _propose(db, job_id, status="failed")
    assert api.get(f"/api/v1/jobs/{job_id}/requirements").json()["status"] == "failed"
    assert api.post(f"/api/v1/jobs/{job_id}/requirements/retry").status_code == 200
    task = db.tasks.find_one({"key": f"{job_id}:1"})
    assert task["status"] == "queued" and task["attempts"] == 0


# Applications


def test_apply_needs_the_notice_and_a_resume_and_happens_once(api, db, screening_on):
    job_id = _open_job(api, db)
    as_user(api, "c@example.com", "candidate")
    api.get("/api/v1/me")
    assert api.post(f"/api/v1/jobs/{job_id}/applications", {}, format="json").status_code == 400
    assert _apply(api, job_id).json()["error"]["code"] == "resume_required"
    _candidate(api, db, "c@example.com")
    assert _apply(api, job_id).status_code == 201
    app = db.applications.find_one()
    assert app["requirements_version"] == 1 and app["screen_revision"] == 1
    assert db.tasks.find_one({"kind": "application.screen", "key": f"{app['_id']}:1"})
    second = _apply(api, job_id)
    assert second.status_code == 409 and second.json()["error"]["code"] == "already_applied"


def test_applicants_ordered_by_coverage_then_time_and_explanations_private(api, db, screening_on):
    job_id = _open_job(api, db)
    for email, final in (("q@example.com", 0.25), ("h@example.com", 0.5), ("n@example.com", None)):
        _candidate(api, db, email)
        _apply(api, job_id)
        if final is not None:
            app = db.applications.find_one(
                {"candidate_user_id": db.users.find_one({"email": email})["_id"]}
            )
            ev = db.match_evaluations.insert_one(
                {
                    "application_id": app["_id"],
                    "screen_revision": 1,
                    "pipeline_version": "v1-off",
                    "requirements_version": 1,
                    "scores": {"base": 0.1, "with_u": final, "with_t": final, "final": final},
                    "requirements": [
                        {
                            "route": "linked",
                            "evidence": {"span": "x", "sentence": "secret sentence"},
                        },
                        {"route": "missing", "evidence": None},
                    ],
                }
            ).inserted_id
            db.applications.update_one({"_id": app["_id"]}, {"$set": {"current_evaluation_id": ev}})
    as_user(api, "emp@example.com", "employer")
    items = api.get(f"/api/v1/jobs/{job_id}/applications").json()["items"]
    assert [i["applicant"]["personal"]["email"] for i in items] == [
        "h@example.com",
        "q@example.com",
        "n@example.com",
    ]
    assert items[0]["routes"] == {"linked": 1, "missing": 1}
    top = items[0]["id"]
    exp = api.get(f"/api/v1/applications/{top}/explanation").json()
    assert exp["scores"]["final"] == 0.5 and exp["requirements"][0]["evidence"]["sentence"]

    as_user(api, "q@example.com", "candidate")
    assert api.get(f"/api/v1/applications/{top}/explanation").status_code == 404
    _employer(api, "other@example.com")
    assert api.get(f"/api/v1/applications/{top}/explanation").status_code == 404
    assert api.get(f"/api/v1/jobs/{job_id}/applications").status_code == 404


def test_outside_the_access_window_the_company_loses_fields_resume_and_quotes(
    api, db, screening_on
):
    job_id = _open_job(api, db)
    _candidate(api, db, "c@example.com")
    _apply(api, job_id)
    app = db.applications.find_one()
    ev = db.match_evaluations.insert_one(
        {
            "scores": {"base": 0.5, "with_u": 0.5, "with_t": 0.5, "final": 0.5},
            "requirements": [{"route": "linked", "evidence": {"span": "x", "sentence": "secret"}}],
        }
    ).inserted_id
    db.applications.update_one({"_id": app["_id"]}, {"$set": {"current_evaluation_id": ev}})
    db.jobs.update_one(
        {"_id": ObjectId(job_id)},
        {"$set": {"status": "closed", "closed_at": utcnow() - timedelta(days=181)}},
    )
    as_user(api, "emp@example.com", "employer")
    row = api.get(f"/api/v1/jobs/{job_id}/applications").json()["items"][0]
    assert "applicant" not in row and row["scores"]["final"] == 0.5
    exp = api.get(f"/api/v1/applications/{app['_id']}/explanation").json()
    assert exp["quotes_shown"] is False and "sentence" not in (
        exp["requirements"][0]["evidence"] or {}
    )
    assert api.get(f"/api/v1/applications/{app['_id']}/resume").status_code == 404
    # a review request made inside the window keeps it open until answered, at most 30 days
    ended = utcnow() - timedelta(days=1)
    db.jobs.update_one(
        {"_id": ObjectId(job_id)}, {"$set": {"closed_at": ended - timedelta(days=180)}}
    )
    rr = db.review_requests.insert_one(
        {
            "application_id": app["_id"],
            "message": "m",
            "answer": None,
            "answered_at": None,
            "created_at": ended - timedelta(days=2),
        }
    ).inserted_id
    assert "applicant" in api.get(f"/api/v1/jobs/{job_id}/applications").json()["items"][0]
    db.review_requests.update_one({"_id": rr}, {"$set": {"created_at": ended - timedelta(days=31)}})
    assert "applicant" not in api.get(f"/api/v1/jobs/{job_id}/applications").json()["items"][0]
    db.review_requests.update_one(
        {"_id": rr}, {"$set": {"created_at": ended + timedelta(hours=12)}}
    )
    assert "applicant" not in api.get(f"/api/v1/jobs/{job_id}/applications").json()["items"][0]


def test_status_moves_withdrawal_and_resume_swap(api, db, screening_on):
    job_id = _open_job(api, db)
    uid, rid = _candidate(api, db, "c@example.com")
    _apply(api, job_id)
    app = db.applications.find_one()
    other = db.resumes.insert_one(
        {"user_id": uid, "filename": "b.pdf", "deleted_at": None}
    ).inserted_id
    swap = api.patch(
        f"/api/v1/applications/{app['_id']}/resume", {"resume_id": str(other)}, format="json"
    )
    assert swap.status_code == 200
    cur = db.applications.find_one()
    assert cur["resume_id"] == other and cur["screen_revision"] == 2
    assert db.tasks.find_one({"kind": "application.screen", "key": f"{app['_id']}:2"})
    as_user(api, "emp@example.com", "employer")
    assert (
        api.patch(
            f"/api/v1/applications/{app['_id']}", {"status": "shortlisted"}, format="json"
        ).status_code
        == 200
    )
    assert (
        api.patch(
            f"/api/v1/applications/{app['_id']}", {"status": "withdrawn"}, format="json"
        ).status_code
        == 404
    )
    as_user(api, "c@example.com", "candidate")
    assert (
        api.patch(
            f"/api/v1/applications/{app['_id']}", {"status": "withdrawn"}, format="json"
        ).status_code
        == 200
    )
    cur = db.applications.find_one()
    assert cur["status"] == "withdrawn" and cur["screen_revision"] == 3
    assert [h["status"] for h in cur["status_history"]] == ["new", "shortlisted", "withdrawn"]
    as_user(api, "emp@example.com", "employer")
    moved = api.patch(f"/api/v1/applications/{app['_id']}", {"status": "hired"}, format="json")
    assert moved.status_code == 409


def test_review_requests(api, db, screening_on):
    job_id = _open_job(api, db)
    _candidate(api, db, "c@example.com")
    _apply(api, job_id)
    aid = str(db.applications.find_one()["_id"])
    rr = api.post(
        f"/api/v1/applications/{aid}/review-requests",
        {"message": "Please look again"},
        format="json",
    )
    assert rr.status_code == 201
    as_user(api, "emp@example.com", "employer")
    assert (
        api.post(
            f"/api/v1/applications/{aid}/review-requests", {"message": "x"}, format="json"
        ).status_code
        == 404
    )
    ans = api.patch(
        f"/api/v1/applications/{aid}/review-requests/{rr.json()['id']}",
        {"answer": "Reviewed"},
        format="json",
    )
    assert ans.status_code == 200 and ans.json()["answer"] == "Reviewed"


# Corrections and the profile suggestion


def test_hiding_a_skill_rescreens_open_applications(api, db, screening_on):
    job_id = _open_job(api, db)
    _candidate(api, db, "c@example.com")
    _apply(api, job_id)
    res = api.post("/api/v1/me/skills/corrections", {"esco_uri": URI + "a"}, format="json")
    assert res.status_code == 200 and res.json()["hidden"]
    app = db.applications.find_one()
    assert app["screen_revision"] == 2
    assert db.tasks.find_one({"kind": "application.screen", "key": f"{app['_id']}:2"})
    api.delete("/api/v1/me/skills/corrections", {"esco_uri": URI + "a"}, format="json")
    assert db.skill_corrections.count_documents({}) == 0
    assert (
        api.post("/api/v1/me/skills/corrections", {"esco_uri": "x"}, format="json").status_code
        == 400
    )


def test_profile_suggestion_is_completed_for_the_contract(api, db, screening_on):
    uid, rid = _candidate(api, db, "c@example.com")
    assert api.get("/api/v1/me/profile-suggestion").json()["state"] == "none"
    db.profile_suggestions.insert_one(
        {
            "resume_id": rid,
            "pipeline_version": "v1-off",
            "suggestion": {
                "personal": {"fullName": "Ada L", "phone": None, "location": "Paris"},
                "academic": [
                    {
                        "institution": "Uni",
                        "program": "Maths",
                        "startDate": None,
                        "graduationDate": None,
                    }
                ],
                "career": {"headline": None, "experience": [], "projects": []},
            },
        }
    )
    s = api.get("/api/v1/me/profile-suggestion").json()["suggestion"]
    assert s["personal"] == {"fullName": "Ada L", "location": "Paris", "email": "c@example.com"}
    assert s["academic"][0]["verified"] is False and s["academic"][0]["recordId"]


# Deletion with the purge, holds, admin


def test_deleting_a_resume_leaves_derived_data_to_the_purge(api, db, screening_on, tmp_path):
    job_id = _open_job(api, db)
    uid, rid = _candidate(api, db, "c@example.com")
    _apply(api, job_id)
    db.extracted_skills.insert_one({"entity_id": rid, "skills": []})
    db.tasks.insert_one(
        {"kind": "resume.resolve", "key": str(rid), "resume_id": rid, "status": "queued"}
    )
    assert api.delete(f"/api/v1/resumes/{rid}").status_code == 204
    assert db.resumes.find_one({"_id": rid})["deleted_at"] is not None
    assert db.extracted_skills.count_documents({"entity_id": rid}) == 1  # the purge removes it
    assert db.tasks.find_one({"kind": "resume.resolve"})["status"] == "cancelled"
    assert db.tasks.find_one({"kind": "resume.purge", "key": str(rid)})["status"] == "queued"
    app = db.applications.find_one()
    assert app["screening_status"] == "resume_removed" and app["screen_revision"] == 2


def test_account_deletion_tombstones_and_blocks_sign_in(api, db, screening_on):
    job_id = _open_job(api, db)
    uid, _ = _candidate(api, db, "c@example.com")
    _apply(api, job_id)
    assert api.delete("/api/v1/me").status_code == 202
    user = db.users.find_one({"_id": uid})
    assert user["status"] == "deleting"
    assert db.applications.find_one()["status"] == "withdrawn"
    assert db.tasks.find_one({"kind": "user.purge", "key": str(uid)})
    assert db.deleted_subjects.find_one({"subject": "c@example.com"})
    assert api.get("/api/v1/me").status_code == 401


def test_legal_holds_and_admin_task_requeue(api, db, screening_on):
    uid, _ = _candidate(api, db, "c@example.com")
    as_user(api, "c@example.com", "candidate")
    assert api.get("/api/v1/admin/legal-holds").status_code == 403
    as_user(api, "admin@example.com", "admin")
    api.get("/api/v1/me")
    hold = api.post(
        "/api/v1/admin/legal-holds",
        {"scope": "user", "target_id": str(uid), "reason": "matter 1"},
        format="json",
    )
    assert hold.status_code == 201 and db.legal_holds.find_one()["user_id"] == uid
    assert len(api.get("/api/v1/admin/legal-holds").json()["items"]) == 1
    assert api.delete(f"/api/v1/admin/legal-holds/{hold.json()['id']}").status_code == 200
    assert api.get("/api/v1/admin/legal-holds").json()["items"] == []
    tid = db.tasks.insert_one(
        {"kind": "resume.extract", "key": "k", "status": "dead", "attempts": 5}
    ).inserted_id
    assert [t["id"] for t in api.get("/api/v1/admin/tasks").json()["items"]] == [str(tid)]
    assert api.post(f"/api/v1/admin/tasks/{tid}/requeue").json()["status"] == "queued"


def test_activation_request_needs_passing_reports(api, db, screening_on):
    as_user(api, "admin@example.com", "admin")
    api.get("/api/v1/me")
    db.pipeline_versions.insert_one(
        {"version": "v1", "agents": True, "reports": {"gate": {"passed": False}}}
    )
    res = api.post("/api/v1/admin/pipeline-versions/v1/activate")
    assert res.status_code == 409 and set(res.json()["error"]["details"]["missing"]) == {
        "gate",
        "retrieval",
        "stability",
    }
    db.pipeline_versions.update_one(
        {"version": "v1"},
        {"$set": {"reports": {k: {"passed": True} for k in ("gate", "retrieval", "stability")}}},
    )
    assert api.post("/api/v1/admin/pipeline-versions/v1/activate").json()["activation_requested"]


def test_screening_reprocess_command(db, screening_on):
    call_command("screening_reprocess")
    assert db.tasks.find_one({"kind": "version.reprocess", "key": "v1-off"})["status"] == "queued"
    settings.SCREENING_ENABLED = False
    with pytest.raises(CommandError):
        call_command("screening_reprocess")


# Off mode


NEW_ENDPOINTS = [
    ("get", "/api/v1/me/profile-suggestion"),
    ("post", "/api/v1/me/skills/corrections"),
    ("get", "/api/v1/jobs/{job}/requirements"),
    ("put", "/api/v1/jobs/{job}/requirements"),
    ("post", "/api/v1/jobs/{job}/requirements/retry"),
    ("post", "/api/v1/jobs/{job}/applications"),
    ("get", "/api/v1/jobs/{job}/applications"),
    ("get", "/api/v1/me/applications"),
    ("get", "/api/v1/applications/{app}"),
    ("get", "/api/v1/applications/{app}/explanation"),
    ("get", "/api/v1/admin/tasks"),
    ("get", "/api/v1/admin/legal-holds"),
    ("delete", "/api/v1/me"),
]


def test_with_screening_off_every_new_endpoint_is_404_and_jobs_publish_as_before(api, db):
    job_id = _draft(api)
    assert "revision" not in db.jobs.find_one({"_id": ObjectId(job_id)})
    assert db.tasks.count_documents({}) == 0
    roles = {"/api/v1/me/": "candidate", "/api/v1/admin/": "admin"}
    for method, path in NEW_ENDPOINTS:
        role = next((r for p, r in roles.items() if path.startswith(p)), "employer")
        as_user(api, f"{role}@example.com", role)
        res = getattr(api, method)(path.format(job=job_id, app=ObjectId()), {}, format="json")
        assert res.status_code == 404, (method, path, res.status_code)
    as_user(api, "emp@example.com", "employer")
    assert api.post(f"/api/v1/jobs/{job_id}/publish").status_code == 200
