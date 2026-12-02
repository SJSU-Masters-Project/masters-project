"""Job requirements, applying, ranked applicants and explanations (screening on)."""

import pytest
from bson import ObjectId
from django.conf import settings

from api.timeutils import utcnow
from tests.conftest import as_user

URI = "http://data.europa.eu/esco/skill/"


@pytest.fixture
def screening_on(db):
    settings.SCREENING_ENABLED = True
    db.pipeline_versions.insert_one({"version": "v1-demo", "agents": True, "active": True})
    yield
    settings.SCREENING_ENABLED = False


def _job(api, db, email="emp@example.com"):
    as_user(api, email, "employer")
    api.get("/api/v1/me")
    api.post("/api/v1/companies", {"name": f"Co {email}"}, format="json")
    job = api.post(
        "/api/v1/jobs",
        {
            "title": "Engineer",
            "description": "We need someone who can do root cause analysis and write reports.",
            "location": "",
            "work_mode": "remote",
            "employment_type": "full_time",
            "skills": [{"name": "Analysis", "required": True}],
            "openings": 1,
        },
        format="json",
    ).json()
    api.post(f"/api/v1/jobs/{job['id']}/publish")
    return job["id"]


def _propose(db, job_id):
    db.requirement_proposals.insert_one(
        {
            "job_id": ObjectId(job_id),
            "pipeline_version": "v1-demo",
            "updated_at": utcnow(),
            "requirements": [
                {"esco_uri": URI + "a", "label": "a", "weight": 1.0},
                {"esco_uri": URI + "b", "label": "b", "weight": 0.5},
            ],
        }
    )


def _candidate_with_resume(api, db, email):
    as_user(api, email, "candidate")
    api.get("/api/v1/me")
    uid = db.users.find_one({"email": email})["_id"]
    db.resumes.insert_one(
        {"user_id": uid, "filename": "cv.docx", "deleted_at": None, "created_at": utcnow()}
    )
    return uid


def test_posting_a_job_queues_requirement_reading(api, db, screening_on):
    job_id = _job(api, db)
    assert db.tasks.find_one({"kind": "job.process", "key": job_id})
    assert api.get(f"/api/v1/jobs/{job_id}/requirements").json()["status"] == "pending"


def test_freeze_drops_excluded_requirements_and_rescreens(api, db, screening_on):
    job_id = _job(api, db)
    assert (
        api.post(f"/api/v1/jobs/{job_id}/requirements/freeze", {}, format="json").status_code == 409
    )
    _propose(db, job_id)
    body = api.post(
        f"/api/v1/jobs/{job_id}/requirements/freeze", {"exclude": [URI + "b"]}, format="json"
    ).json()
    assert body["status"] == "frozen" and body["frozen"]["version"] == 1
    assert [r["esco_uri"] for r in body["frozen"]["requirements"]] == [URI + "a"]

    _candidate_with_resume(api, db, "c@example.com")
    assert api.post(f"/api/v1/jobs/{job_id}/applications").status_code == 201
    app = db.applications.find_one()
    as_user(api, "emp@example.com", "employer")
    body = api.post(f"/api/v1/jobs/{job_id}/requirements/freeze", {}, format="json").json()
    assert body["frozen"]["version"] == 2 and len(body["frozen"]["requirements"]) == 2
    assert db.applications.find_one({"_id": app["_id"]})["screen_revision"] == 2
    assert db.tasks.find_one({"kind": "application.screen", "key": f"{app['_id']}:2"})


def test_apply_needs_a_resume_and_happens_once(api, db, screening_on):
    job_id = _job(api, db)
    as_user(api, "c@example.com", "candidate")
    api.get("/api/v1/me")
    assert api.post(f"/api/v1/jobs/{job_id}/applications").json()["error"]["code"] == (
        "resume_required"
    )
    _candidate_with_resume(api, db, "c@example.com")
    assert api.post(f"/api/v1/jobs/{job_id}/applications").status_code == 201
    second = api.post(f"/api/v1/jobs/{job_id}/applications")
    assert second.status_code == 409 and second.json()["error"]["code"] == "already_applied"


def test_applicants_ranked_by_coverage_and_explanations_are_private(api, db, screening_on):
    job_id = _job(api, db)
    scores = {"low@example.com": 0.2, "high@example.com": 0.8, "none@example.com": None}
    for email, final in scores.items():
        _candidate_with_resume(api, db, email)
        api.post(f"/api/v1/jobs/{job_id}/applications")
        if final is not None:
            app = db.applications.find_one(
                {"candidate_user_id": db.users.find_one({"email": email})["_id"]}
            )
            ev = db.match_evaluations.insert_one(
                {
                    "scores": {"base": 0.1, "with_u": final, "with_t": final, "final": final},
                    "requirements": [{"route": "linked"}, {"route": "missing"}],
                }
            ).inserted_id
            db.applications.update_one({"_id": app["_id"]}, {"$set": {"current_evaluation_id": ev}})

    as_user(api, "emp@example.com", "employer")
    items = api.get(f"/api/v1/jobs/{job_id}/applications").json()["items"]
    assert [i["email"] for i in items] == [
        "high@example.com",
        "low@example.com",
        "none@example.com",
    ]
    assert items[0]["routes"] == {"linked": 1, "missing": 1}
    high = items[0]["id"]
    assert api.get(f"/api/v1/applications/{high}/explanation").json()["scores"]["final"] == 0.8

    as_user(api, "low@example.com", "candidate")
    assert api.get(f"/api/v1/applications/{high}/explanation").status_code == 404
    _job(api, db, "other@example.com")
    assert api.get(f"/api/v1/applications/{high}/explanation").status_code == 404
    assert api.get(f"/api/v1/jobs/{job_id}/applications").status_code == 404
    as_user(api, "high@example.com", "candidate")
    assert api.get(f"/api/v1/applications/{high}/explanation").status_code == 200
    assert api.get("/api/v1/me/applications").json()["items"][0]["scores"]["final"] == 0.8
