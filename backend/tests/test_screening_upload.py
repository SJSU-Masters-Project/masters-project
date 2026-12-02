"""Resume upload with the screening switch on and off."""

from io import BytesIO

import pytest
from django.conf import settings

from tests.conftest import as_user
from tests.resume_fixtures import make_pdf_with_text


@pytest.fixture
def screening_on():
    settings.SCREENING_ENABLED = True
    yield
    settings.SCREENING_ENABLED = False


def _upload(api, data=None):
    f = BytesIO(data or make_pdf_with_text("Python developer with Django experience"))
    f.name = "cv.pdf"
    return api.post("/api/v1/resumes", {"file": f}, format="multipart")


def test_with_screening_on_upload_queues_extraction_and_extracts_nothing(api, db, screening_on):
    as_user(api, "cand@example.com", "candidate")
    res = _upload(api)
    assert res.status_code == 201 and res.json()["text_status"] == "pending"
    doc = db.resumes.find_one()
    assert doc["text"] == "" and doc["text_status"] == "pending"
    task = db.tasks.find_one({"kind": "resume.extract"})
    assert task["key"] == str(doc["_id"]) and task["status"] == "queued"
    assert task["resume_id"] == doc["_id"] and task["user_id"] == doc["user_id"]


def test_with_screening_off_upload_extracts_in_the_request_and_queues_nothing(api, db):
    as_user(api, "cand@example.com", "candidate")
    res = _upload(api)
    assert res.status_code == 201 and res.json()["text_status"] == "done"
    assert "Python developer" in db.resumes.find_one()["text"]
    assert db.tasks.count_documents({}) == 0
