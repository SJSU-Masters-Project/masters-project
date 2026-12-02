"""resume.extract end to end against the database, with the real models (marked `models`)."""
import shutil
from pathlib import Path

import pytest
from bson import ObjectId

from screening import queue as q
from screening import versions
from screening.worker import Worker, load_models

FILES = Path(__file__).parent / "files"
pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def models():
    return load_models()


@pytest.fixture
def stack(db, tmp_path, monkeypatch, models):
    monkeypatch.setenv("RESUME_LOCAL_ROOT", str(tmp_path))
    q.ensure_indexes(db)
    versions.bootstrap(db, "v1-off")
    uid = ObjectId()
    db.users.insert_one({"_id": uid, "status": "active"})

    def upload(name):
        rid = ObjectId()
        key = f"resumes/{uid}/{rid}{Path(name).suffix}"
        (tmp_path / key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(FILES / name, tmp_path / key)
        db.resumes.insert_one({"_id": rid, "user_id": uid, "deleted_at": None, "text_status": "pending",
                               "storage": {"backend": "local", "key": key}})
        q.enqueue(db, "resume.extract", str(rid), user_id=uid, resume_id=rid)
        return rid

    return db, Worker(db, "v1-off", models), upload


def test_a_pdf_resume_gets_linked_skills_with_their_sentences(stack):
    db, worker, upload = stack
    rid = upload("resume_10004.pdf")
    assert worker.run_one()
    r = db.resumes.find_one({"_id": rid})
    doc = db.extracted_skills.find_one({"_id": r["current_extraction_id"]})
    assert r["text_status"] == "done" and r["language_flag"] is None and doc["was_current"]
    labels = {s["label"] for s in doc["skills"]}
    assert "electrical testing methods" in labels and len(doc["skills"]) > 30
    assert all(s["segment"] and s["source"] == "linked" for s in doc["skills"])
    assert any(u["span"] == "AutoCAD" for u in doc["unlinked_spans"])
    assert db.tasks.find_one({"kind": "resume.resolve"})["status"] == "queued"


def test_an_empty_pdf_is_marked_empty_and_a_spanish_resume_is_flagged(stack):
    db, worker, upload = stack
    empty, spanish = upload("empty.pdf"), upload("resume_es.docx")
    assert worker.run_one() and worker.run_one()
    assert db.resumes.find_one({"_id": empty})["text_status"] == "empty"
    assert db.resumes.find_one({"_id": spanish})["language_flag"] == "not_english"


def test_a_file_that_is_not_a_resume_is_marked_failed_with_its_reason(stack):
    db, worker, upload = stack
    rid = upload("not_a_resume.pdf")
    assert worker.run_one()
    r = db.resumes.find_one({"_id": rid})
    assert r["text_status"] == "failed" and "not a PDF" in r["text_failure"]
