"""What the worker does for each task kind. Each handler computes outside any transaction, then writes every
derived document inside the task's fenced completion (screening.queue.complete)."""
import hashlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from pymongo import ReturnDocument

from screening import queue as q
from screening import storage
from screening.pipeline import context_of, documents
from screening.textread import Refused, extract_text, is_english

ROOT = Path(__file__).resolve().parents[1]


def _code_identity():
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    lock = ROOT / "uv.lock"
    return {"commit": commit, "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None}


CODE = _code_identity()


class Models:
    """The taggers and linker, loaded once per worker."""

    def __init__(self, taggers, linker, labels):
        self.taggers, self.linker, self.labels = taggers, linker, labels


def resume_extract(db, task, models):
    """Text, language flag and base extraction for one resume (design section 5, `resume.extract`)."""
    resume = db.resumes.find_one({"_id": task["resume_id"]})
    try:
        text, _ = extract_text(storage.read(resume["storage"]))
        status, reason = ("done" if text else "empty"), None
    except Refused as e:
        text, status, reason = "", "failed", e.reason
    english = is_english(text) if text else True
    skills, unlinked = [], []
    if text:
        spans = documents([str(task["resume_id"])], [text], models.taggers, models.linker)
        for r in spans.itertuples(index=False):
            row = {"span": r.text, "start": int(r.start), "end": int(r.end), "kind": r.kind,
                   "segment": context_of(text, r.start)}
            if r.similarity > models.linker.threshold:
                skills.append({**row, "label": models.labels[r.nearest], "esco_uri": r.nearest,
                               "score": float(r.similarity), "source": "linked", "citation": None})
            else:
                unlinked.append({**row, "best_label": models.labels[r.nearest], "best_score": float(r.similarity),
                                 "outcome": None})
    now = datetime.now(UTC)
    doc_key = {"entity_type": "resume", "entity_id": task["resume_id"], "backend": "agentic",
               "pipeline_version": task["pipeline_version"]}

    def write(session):
        doc = db.extracted_skills.find_one_and_update(
            doc_key,
            {"$setOnInsert": {**doc_key, "user_id": task["user_id"], "run_id": task["_id"], "skills": skills,
                              "unlinked_spans": unlinked, "resolved": False, "code": CODE, "created_at": now},
             "$set": {"was_current": True}},
            upsert=True, session=session, return_document=ReturnDocument.AFTER)
        db.resumes.update_one({"_id": task["resume_id"]}, {"$set": {
            "text": text, "text_status": status, "text_chars": len(text), "text_failure": reason,
            "language_flag": None if english else "not_english", "processing_status": "extracted",
            "current_extraction_id": doc["_id"], "updated_at": now}}, session=session)
        if text:
            q.enqueue(db, "resume.resolve", str(task["resume_id"]), session=session, user_id=task["user_id"],
                      resume_id=task["resume_id"])
        return status

    return q.complete(db, task, write)


HANDLERS = {"resume.extract": resume_extract}
