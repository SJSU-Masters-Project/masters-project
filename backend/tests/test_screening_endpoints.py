"""GET /api/v1/screening/status and GET /api/v1/me/skills."""

import pytest
from bson import ObjectId
from django.conf import settings

from api.timeutils import utcnow
from tests.conftest import as_user


@pytest.fixture
def screening_on(db):
    settings.SCREENING_ENABLED = True
    db.pipeline_versions.insert_one({"version": "v1-off", "agents": False, "active": True})
    yield
    settings.SCREENING_ENABLED = False


def _candidate(api, db):
    as_user(api, "cand@example.com", "candidate")
    api.get("/api/v1/me")
    return db.users.find_one({"email": "cand@example.com"})["_id"]


def _resume(db, uid, **fields):
    rid = ObjectId()
    db.resumes.insert_one(
        {
            "_id": rid,
            "user_id": uid,
            "filename": "cv.pdf",
            "deleted_at": None,
            "created_at": utcnow(),
            "text_status": "pending",
            **fields,
        }
    )
    return rid


def test_both_endpoints_return_404_with_screening_off(api, db):
    _candidate(api, db)
    assert api.get("/api/v1/screening/status").status_code == 404
    assert api.get("/api/v1/me/skills").status_code == 404


def test_status_answers_every_signed_in_role(api, db, screening_on):
    for i, role in enumerate(["candidate", "employer", "admin"]):
        as_user(api, f"u{i}@example.com", role)
        res = api.get("/api/v1/screening/status")
        assert res.status_code == 200
        assert res.json() == {
            "enabled": True,
            "version": "v1-off",
            "agents": False,
            "qualified": False,
        }


def test_skills_need_a_signed_in_candidate(api, db, screening_on):
    assert api.get("/api/v1/me/skills").status_code == 401
    as_user(api, "emp@example.com", "employer")
    assert api.get("/api/v1/me/skills").status_code == 403


def test_skills_without_a_resume(api, db, screening_on):
    _candidate(api, db)
    body = api.get("/api/v1/me/skills").json()
    assert body["state"] == "no_resume" and body["resume"] is None and body["skills"] == []


def test_skills_while_pending_and_when_ready(api, db, screening_on):
    uid = _candidate(api, db)
    rid = _resume(db, uid)
    assert api.get("/api/v1/me/skills").json()["state"] == "pending"
    eid = db.extracted_skills.insert_one(
        {
            "entity_id": rid,
            "skills": [
                {
                    "label": "Python (computer programming)",
                    "esco_uri": "http://data.europa.eu/esco/skill/x",
                    "span": "Python",
                    "segment": "Built APIs in Python.",
                    "source": "linked",
                    "score": 0.81,
                    "citation": None,
                }
            ],
            "unlinked_spans": [{"span": "AutoCAD", "segment": "Used AutoCAD.", "outcome": None}],
        }
    ).inserted_id
    db.resumes.update_one(
        {"_id": rid}, {"$set": {"text_status": "done", "current_extraction_id": eid}}
    )
    body = api.get("/api/v1/me/skills").json()
    assert body["state"] == "ready"
    assert body["skills"][0]["sentence"] == "Built APIs in Python."
    assert body["unlinked"] == [{"span": "AutoCAD", "sentence": "Used AutoCAD.", "outcome": None}]


def test_skills_report_an_empty_resume(api, db, screening_on):
    uid = _candidate(api, db)
    _resume(db, uid, text_status="empty")
    assert api.get("/api/v1/me/skills").json()["state"] == "empty"
