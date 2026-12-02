"""Real Mongo concurrency constraint for candidate-owned screening requests."""

import pytest
from bson import ObjectId
from pymongo.errors import DuplicateKeyError


def test_only_one_active_screening_request_per_candidate_and_job(db):
    candidate, job = ObjectId(), ObjectId()
    scope = {"candidate_user_id": candidate, "job_id": job}
    for status in ("done", "partial", "failed"):
        db.screening_runs.insert_one({**scope, "status": status})
    active = db.screening_runs.insert_one({**scope, "status": "requested"}).inserted_id
    with pytest.raises(DuplicateKeyError):
        db.screening_runs.insert_one({**scope, "status": "running"})
    db.screening_runs.insert_one({**scope, "job_id": ObjectId(), "status": "requested"})
    db.screening_runs.insert_one({**scope, "candidate_user_id": ObjectId(), "status": "requested"})
    db.screening_runs.update_one({"_id": active}, {"$set": {"status": "partial"}})
    db.screening_runs.insert_one({**scope, "status": "requested"})
